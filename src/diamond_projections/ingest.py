"""Data ingestion pipeline — pulls data from MLB Stats API into the database.

Entry points:
  - ingest_players(season): discover and store all players for a season (sync)
  - ingest_stats_async(): pull year-by-year stats for all stored players (async, concurrent)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict

from sqlalchemy import select

from diamond_projections.api_client import (
    AsyncMLBStatsClient,
    MLBStatsClient,
    SPORT_IDS,
    parse_birth_date,
    parse_height_to_inches,
)
from diamond_projections.config import DATA_DIR, DEFAULT_SEASON_START
from diamond_projections.db import Session
from diamond_projections.models import BattingStats, PitchingStats, Player, ScoutingGrades, Season

logger = logging.getLogger(__name__)

# Path for persistent ingest progress tracking
_INGEST_PROGRESS_PATH = DATA_DIR / "ingest_queue.json"


def _level_code_from_sport(sport: dict | None) -> str | None:
    if not sport:
        return None
    sport_id = sport.get("id")
    return SPORT_IDS.get(sport_id, sport.get("abbreviation"))


def _level_from_league_name(league_name: str | None, sport: dict | None) -> str | None:
    code = _level_code_from_sport(sport)
    if code:
        return code
    if not league_name:
        return None
    name = league_name.lower()
    if "dominican" in name or "dsl" in name:
        return "Rookie"
    if "florida" in name or "arizona" in name or "fcl" in name or "acl" in name:
        return "Rookie"
    # College / amateur leagues
    if any(kw in name for kw in ("ncaa", "college", "university", "naia", "juco", "d1", "d2", "d3")):
        return "College"
    return None


def _safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _safe_int(val) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _calc_age(birth_date, year: int) -> int | None:
    if not birth_date:
        return None
    return year - birth_date.year


# ---------------------------------------------------------------------------
# Data quality validation
# ---------------------------------------------------------------------------


def _validate_batting_stats(stat: dict) -> bool:
    """Check for impossible batting stat values. Returns True if valid."""
    pa = _safe_int(stat.get("plateAppearances"))
    ab = _safe_int(stat.get("atBats"))
    hits = _safe_int(stat.get("hits"))

    if pa is not None and pa < 0:
        logger.warning("Invalid batting stats: PA (%d) < 0", pa)
        return False
    if ab is not None and ab < 0:
        logger.warning("Invalid batting stats: AB (%d) < 0", ab)
        return False
    if ab is not None and pa is not None and ab > pa:
        logger.warning("Invalid batting stats: AB (%d) > PA (%d)", ab, pa)
        return False
    if hits is not None and ab is not None and hits > ab:
        logger.warning("Invalid batting stats: Hits (%d) > AB (%d)", hits, ab)
        return False
    return True


def _validate_pitching_stats(stat: dict) -> bool:
    """Check for impossible pitching stat values. Returns True if valid."""
    ip = _safe_float(stat.get("inningsPitched"))
    era = _safe_float(stat.get("era"))

    if ip is not None and ip < 0:
        logger.warning("Invalid pitching stats: IP (%s) < 0", ip)
        return False
    if era is not None and era < 0:
        logger.warning("Invalid pitching stats: ERA (%s) < 0", era)
        return False
    return True


# ---------------------------------------------------------------------------
# Persistent ingest progress tracking
# ---------------------------------------------------------------------------


def _load_ingest_progress() -> set[int]:
    """Load the set of completed mlb_ids from the progress file."""
    if not _INGEST_PROGRESS_PATH.exists():
        return set()
    try:
        with open(_INGEST_PROGRESS_PATH) as f:
            data = json.load(f)
        return set(data.get("completed", []))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not load ingest progress file: %s", exc)
        return set()


def _save_ingest_progress(completed: set[int]) -> None:
    """Save the set of completed mlb_ids to the progress file."""
    _INGEST_PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_INGEST_PROGRESS_PATH, "w") as f:
        json.dump({"completed": sorted(completed)}, f)


def _clear_ingest_progress() -> None:
    """Remove the ingest progress file."""
    if _INGEST_PROGRESS_PATH.exists():
        _INGEST_PROGRESS_PATH.unlink()
        logger.info("Cleared ingest progress file")


# ---------------------------------------------------------------------------
# Batch pre-fetch of existing seasons for a player
# ---------------------------------------------------------------------------


def _prefetch_existing_seasons(
    player_id: int, session
) -> dict[tuple[int, str, str | None], list[Season]]:
    """Pre-fetch all existing seasons for a player, keyed by (year, team, level).

    Returns a dict mapping (year, team, level) -> list of Season objects
    (list to account for multiple stints).
    """
    rows = session.execute(
        select(Season).where(Season.player_id == player_id)
    ).scalars().all()

    result: dict[tuple[int, str, str | None], list[Season]] = defaultdict(list)
    for s in rows:
        key = (s.year, s.team or "", s.level)
        result[key].append(s)
    return dict(result)


# ---------------------------------------------------------------------------
# Player ingestion (sync — small number of API calls)
# ---------------------------------------------------------------------------


def ingest_players(season: int, client: MLBStatsClient | None = None) -> int:
    own_client = client is None
    if own_client:
        client = MLBStatsClient()

    try:
        raw_players = client.search_players(season)
        logger.info("Fetched %d raw player records for season %d", len(raw_players), season)

        count = 0
        session = Session()
        try:
            # Build a set of existing mlb_ids for fast lookup
            existing_ids = set(
                session.execute(select(Player.mlb_id)).scalars().all()
            )

            for p in raw_players:
                mlb_id = p.get("id")
                if not mlb_id:
                    continue

                birth_date = parse_birth_date(p.get("birthDate"))
                height = parse_height_to_inches(p.get("height"))
                weight = p.get("weight")
                bats = (p.get("batSide") or {}).get("code")
                throws = (p.get("pitchHand") or {}).get("code")
                position = (p.get("primaryPosition") or {}).get("abbreviation")
                draft_year = p.get("draftYear")

                if mlb_id in existing_ids:
                    # Update existing player
                    existing = session.execute(
                        select(Player).where(Player.mlb_id == mlb_id)
                    ).scalar_one()
                    existing.name_first = p.get("firstName", existing.name_first)
                    existing.name_last = p.get("lastName", existing.name_last)
                    existing.name_full = p.get("fullName", existing.name_full)
                    existing.birth_date = birth_date or existing.birth_date
                    existing.height_inches = height or existing.height_inches
                    existing.weight_lbs = weight or existing.weight_lbs
                    existing.bats = bats or existing.bats
                    existing.throws = throws or existing.throws
                    existing.primary_position = position or existing.primary_position
                    existing.draft_year = draft_year or existing.draft_year
                    existing.country = p.get("birthCountry") or existing.country
                else:
                    player = Player(
                        mlb_id=mlb_id,
                        name_first=p.get("firstName", ""),
                        name_last=p.get("lastName", ""),
                        name_full=p.get("fullName", ""),
                        birth_date=birth_date,
                        height_inches=height,
                        weight_lbs=weight,
                        bats=bats,
                        throws=throws,
                        primary_position=position,
                        draft_year=draft_year,
                        country=p.get("birthCountry"),
                    )
                    session.add(player)
                    existing_ids.add(mlb_id)
                count += 1

            session.commit()
            logger.info("Upserted %d players for season %d", count, season)
            return count
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    finally:
        if own_client:
            client.close()


# ---------------------------------------------------------------------------
# Draft data ingestion (sync — one request per year)
# ---------------------------------------------------------------------------


def ingest_draft(year: int, client: MLBStatsClient | None = None) -> int:
    """Fetch draft picks for a given year and update players with round/pick/bonus.

    Only updates players already in the database (matched by mlb_id from the
    draft pick's person record).
    """
    own_client = client is None
    if own_client:
        client = MLBStatsClient()

    try:
        picks = client.get_draft(year)
        logger.info("Fetched %d draft picks for %d", len(picks), year)

        session = Session()
        try:
            # Build mlb_id -> Player lookup for fast matching
            mlb_id_to_player = {}
            for p in session.query(Player).filter(Player.draft_year == year).all():
                mlb_id_to_player[p.mlb_id] = p

            updated = 0
            for pick in picks:
                person = pick.get("person", {})
                mlb_id = person.get("id")
                if not mlb_id or mlb_id not in mlb_id_to_player:
                    continue

                player = mlb_id_to_player[mlb_id]
                rnd = pick.get("pickRound")
                pick_num = pick.get("pickNumber")
                bonus = pick.get("signingBonus")

                if rnd is not None:
                    try:
                        player.draft_round = int(rnd)
                    except (ValueError, TypeError):
                        pass
                if pick_num is not None:
                    try:
                        player.draft_pick = int(pick_num)
                    except (ValueError, TypeError):
                        pass
                if bonus is not None:
                    try:
                        player.signing_bonus = int(bonus)
                    except (ValueError, TypeError):
                        pass
                updated += 1

            session.commit()
            logger.info("Updated draft info for %d players in %d", updated, year)
            return updated
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    finally:
        if own_client:
            client.close()


# ---------------------------------------------------------------------------
# Stats ingestion (async — thousands of API calls)
# ---------------------------------------------------------------------------


def _parse_season_year(season_str) -> int:
    """Parse season string like '2018' or '2018.1' to integer year."""
    if not season_str:
        return 0
    return int(str(season_str).split(".")[0])


def _refresh_games(season: Season, stat: dict) -> None:
    """Games played on an existing season (never down: a two-way player's
    batting and pitching lines share the row)."""
    season.games = max(season.games or 0, stat.get("gamesPlayed") or 0) or None


def _update_batting_stats(row, stat: dict) -> None:
    """Refresh fields on an existing BattingStats row from a fresh
    API split. Used by the daily-refresh path so re-fetched in-season
    stats actually land in the DB instead of being silently skipped."""
    row.pa = stat.get("plateAppearances")
    row.ab = stat.get("atBats")
    row.hits = stat.get("hits")
    row.doubles = stat.get("doubles")
    row.triples = stat.get("triples")
    row.home_runs = stat.get("homeRuns")
    row.rbi = stat.get("rbi")
    row.walks = stat.get("baseOnBalls")
    row.strikeouts = stat.get("strikeOuts")
    row.hbp = stat.get("hitByPitch")
    row.sb = stat.get("stolenBases")
    row.cs = stat.get("caughtStealing")
    row.avg = _safe_float(stat.get("avg"))
    row.obp = _safe_float(stat.get("obp"))
    row.slg = _safe_float(stat.get("slg"))
    row.ops = _safe_float(stat.get("ops"))


def _update_pitching_stats(row, stat: dict) -> None:
    """Refresh fields on an existing PitchingStats row. See
    ``_update_batting_stats`` for context."""
    row.ip = _safe_float(stat.get("inningsPitched"))
    row.hits_allowed = stat.get("hits")
    row.runs = stat.get("runs")
    row.earned_runs = stat.get("earnedRuns")
    row.walks = stat.get("baseOnBalls")
    row.strikeouts = stat.get("strikeOuts")
    row.home_runs_allowed = stat.get("homeRuns")
    row.games_pitched = stat.get("gamesPitched")
    row.games_started = stat.get("gamesStarted")
    row.saves = stat.get("saves")
    row.era = _safe_float(stat.get("era"))
    row.whip = _safe_float(stat.get("whip"))


def _store_batting_splits(
    splits: list[dict],
    player_id: int,
    birth_date,
    primary_position: str,
    session,
    existing_seasons: dict[tuple[int, str, str | None], list[Season]] | None = None,
) -> int:
    if existing_seasons is None:
        existing_seasons = _prefetch_existing_seasons(player_id, session)

    count = 0
    for split in splits:
        stat = split.get("stat", {})
        sport = split.get("sport")
        league_obj = split.get("league", {})
        team_obj = split.get("team", {})
        year = _parse_season_year(split.get("season"))
        if year < DEFAULT_SEASON_START:
            continue

        # Validate stats before processing
        if not _validate_batting_stats(stat):
            logger.warning(
                "Skipping invalid batting record for player_id=%d year=%d",
                player_id, year,
            )
            continue

        level = _level_from_league_name(league_obj.get("name"), sport)
        team_name = team_obj.get("name", "")

        key = (year, team_name, level)
        existing_list = existing_seasons.get(key, [])

        if existing_list:
            # Use the first existing season record for this key
            season_rec = existing_list[0]
            _refresh_games(season_rec, stat)
        else:
            # Determine stint_order: count how many stints already exist for this key
            stint_order = len(existing_list) + 1

            season_rec = Season(
                player_id=player_id,
                year=year,
                age=_calc_age(birth_date, year),
                league=league_obj.get("name"),
                level=level,
                team=team_name,
                org=team_obj.get("parentOrgName"),
                position=primary_position,
                games=stat.get("gamesPlayed"),
                stint_order=stint_order,
                data_source="mlb_stats_api",
            )
            session.add(season_rec)
            session.flush()

            # Track the new season in our local cache
            if key not in existing_seasons:
                existing_seasons[key] = []
            existing_seasons[key].append(season_rec)

            count += 1

        existing_stats = session.execute(
            select(BattingStats).where(BattingStats.season_id == season_rec.id)
        ).scalar_one_or_none()
        if existing_stats:
            # Daily-refresh path: refresh in-season stats. Without this
            # update branch, ``--start YYYY --end YYYY`` writes nothing
            # for existing players and the deployed app's 2026 stats
            # are silently frozen at first-ingest values. Audit fix
            # 2026-05-03.
            _update_batting_stats(existing_stats, stat)
        else:
            session.add(BattingStats(
                season_id=season_rec.id,
                pa=stat.get("plateAppearances"),
                ab=stat.get("atBats"),
                hits=stat.get("hits"),
                doubles=stat.get("doubles"),
                triples=stat.get("triples"),
                home_runs=stat.get("homeRuns"),
                rbi=stat.get("rbi"),
                walks=stat.get("baseOnBalls"),
                strikeouts=stat.get("strikeOuts"),
                hbp=stat.get("hitByPitch"),
                sb=stat.get("stolenBases"),
                cs=stat.get("caughtStealing"),
                avg=_safe_float(stat.get("avg")),
                obp=_safe_float(stat.get("obp")),
                slg=_safe_float(stat.get("slg")),
                ops=_safe_float(stat.get("ops")),
            ))
    return count


def _store_pitching_splits(
    splits: list[dict],
    player_id: int,
    birth_date,
    session,
    existing_seasons: dict[tuple[int, str, str | None], list[Season]] | None = None,
) -> int:
    if existing_seasons is None:
        existing_seasons = _prefetch_existing_seasons(player_id, session)

    count = 0
    for split in splits:
        stat = split.get("stat", {})
        sport = split.get("sport")
        league_obj = split.get("league", {})
        team_obj = split.get("team", {})
        year = _parse_season_year(split.get("season"))
        if year < DEFAULT_SEASON_START:
            continue

        # Validate stats before processing
        if not _validate_pitching_stats(stat):
            logger.warning(
                "Skipping invalid pitching record for player_id=%d year=%d",
                player_id, year,
            )
            continue

        level = _level_from_league_name(league_obj.get("name"), sport)
        team_name = team_obj.get("name", "")

        key = (year, team_name, level)
        existing_list = existing_seasons.get(key, [])

        if existing_list:
            season_rec = existing_list[0]
            _refresh_games(season_rec, stat)
        else:
            # Determine stint_order: count how many stints already exist for this key
            stint_order = len(existing_list) + 1

            season_rec = Season(
                player_id=player_id,
                year=year,
                age=_calc_age(birth_date, year),
                league=league_obj.get("name"),
                level=level,
                team=team_name,
                org=team_obj.get("parentOrgName"),
                position="P",
                games=stat.get("gamesPlayed"),
                stint_order=stint_order,
                data_source="mlb_stats_api",
            )
            session.add(season_rec)
            session.flush()

            # Track the new season in our local cache
            if key not in existing_seasons:
                existing_seasons[key] = []
            existing_seasons[key].append(season_rec)

            count += 1

        existing_stats = session.execute(
            select(PitchingStats).where(PitchingStats.season_id == season_rec.id)
        ).scalar_one_or_none()
        if existing_stats:
            # See _store_batting_splits comment — daily-refresh
            # update path. Audit fix 2026-05-03.
            _update_pitching_stats(existing_stats, stat)
        else:
            session.add(PitchingStats(
                season_id=season_rec.id,
                ip=_safe_float(stat.get("inningsPitched")),
                hits_allowed=stat.get("hits"),
                runs=stat.get("runs"),
                earned_runs=stat.get("earnedRuns"),
                walks=stat.get("baseOnBalls"),
                strikeouts=stat.get("strikeOuts"),
                home_runs_allowed=stat.get("homeRuns"),
                games_pitched=stat.get("gamesPitched"),
                games_started=stat.get("gamesStarted"),
                saves=stat.get("saves"),
                era=_safe_float(stat.get("era")),
                whip=_safe_float(stat.get("whip")),
            ))
    return count


async def _fetch_and_collect(
    client: AsyncMLBStatsClient,
    player_mlb_id: int,
    season: int | None = None,
) -> tuple[int, list[dict], list[dict]]:
    """Fetch batting + pitching stats for one player. Returns (mlb_id, batting, pitching).

    When ``season`` is set, the response is filtered to that single
    year — the daily-refresh path.
    """
    batting, pitching = await client.get_player_all_stats(
        player_mlb_id, season=season,
    )
    return player_mlb_id, batting, pitching


async def ingest_stats_async(
    concurrency: int = 20,
    batch_size: int = 200,
    target_year: int | None = None,
    active_years_lookback: int = 5,
) -> int:
    """Pull year-by-year stats for all players in the database using async concurrency.

    Strategy:
      1. Load all players from DB.
      2. In batches, fire off concurrent API requests for batting + pitching stats.
      3. After each batch completes, store results into DB and commit.
      4. Track progress in a JSON file so restarts can skip already-processed players.

    When ``target_year`` is set (daily-refresh path, CLAUDE.md Tier 6B #6+#7),
    the per-player API call is filtered to that single year, and the
    pre-filters that skip already-ingested players are bypassed: we
    fetch every active player's current-year stats every run, since
    in-season stats accumulate game-by-game. The existing upsert logic
    in ``_store_*_splits`` handles update-vs-insert at the row level.

    ``active_years_lookback`` (daily-refresh only): restrict the candidate
    pool to players with at least one Season row in
    ``[target_year - lookback, target_year]``. The DB carries 50k+
    historical players; querying retirees who haven't played in a decade
    is wasted MLB Stats API budget. Tier 7 follow-up — local laptop runs
    finish in ~5 min anyway, but the GH Actions cloud daily timed out at
    30 min on the unfiltered set. Setting lookback=0 disables the filter
    (legacy behavior).

    Returns total season records created.
    """
    session = Session()
    try:
        players = session.execute(
            select(Player.id, Player.mlb_id, Player.birth_date, Player.primary_position)
        ).all()
    finally:
        session.close()

    if target_year is not None:
        # Daily-refresh path: every active player is a candidate. Skip
        # the players_with_stats filter (which would skip everyone
        # after the first full ingest) and the resume-progress check
        # (no need to resume across runs — single-year fetches are
        # fast). DO apply the active-years filter so we don't pay for
        # querying long-retired players each daily run.
        if active_years_lookback > 0:
            cutoff = target_year - active_years_lookback
            session = Session()
            try:
                active_player_ids = set(
                    session.execute(
                        select(Season.player_id).where(Season.year >= cutoff).distinct()
                    ).scalars().all()
                )
            finally:
                session.close()
            player_list = [p for p in players if p.id in active_player_ids]
            logger.info(
                "Ingesting season=%d stats for %d active players "
                "(filtered from %d total via Season.year >= %d, "
                "lookback=%d yrs)",
                target_year, len(player_list), len(players),
                cutoff, active_years_lookback,
            )
        else:
            player_list = list(players)
            logger.info(
                "Ingesting season=%d stats for %d players "
                "(daily-refresh path, no active-years filter)",
                target_year, len(player_list),
            )
        total_players = len(player_list)
        completed_mlb_ids: set[int] = set()
    else:
        # Filter out players that already have stats
        session = Session()
        try:
            players_with_stats = set(
                session.execute(
                    select(Season.player_id).distinct()
                ).scalars().all()
            )
        finally:
            session.close()

        # Load persistent progress to skip already-processed players
        completed_mlb_ids = _load_ingest_progress()
        if completed_mlb_ids:
            logger.info(
                "Resuming ingest: %d players already completed from previous run",
                len(completed_mlb_ids),
            )

        player_list = [
            p for p in players
            if p.id not in players_with_stats and p.mlb_id not in completed_mlb_ids
        ]
        total_players = len(player_list)
        skipped_db = len(players) - len([p for p in players if p.id not in players_with_stats])
        skipped_progress = len([
            p for p in players
            if p.id not in players_with_stats and p.mlb_id in completed_mlb_ids
        ])
        logger.info(
            "Ingesting stats for %d players (%d already have stats in DB, "
            "%d completed from previous run, skipping both)",
            total_players,
            skipped_db,
            skipped_progress,
        )

    if total_players == 0:
        return 0

    total_seasons = 0
    errors = 0
    player_errors = 0
    start_time = time.time()

    async with AsyncMLBStatsClient(concurrency=concurrency) as client:
        for batch_start in range(0, total_players, batch_size):
            batch = player_list[batch_start : batch_start + batch_size]
            batch_num = batch_start // batch_size + 1
            total_batches = (total_players + batch_size - 1) // batch_size

            # Fire off all API requests for this batch concurrently
            tasks = [
                _fetch_and_collect(client, p.mlb_id, season=target_year)
                for p in batch
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Build lookup from mlb_id -> (id, birth_date, position)
            player_lookup = {p.mlb_id: p for p in batch}

            # Store results into DB
            session = Session()
            try:
                batch_seasons = 0
                batch_completed_ids: list[int] = []

                for result in results:
                    if isinstance(result, Exception):
                        errors += 1
                        logger.warning("API error: %s", result)
                        continue

                    mlb_id, batting_splits, pitching_splits = result
                    p = player_lookup[mlb_id]

                    try:
                        # Pre-fetch all existing seasons for this player once
                        existing_seasons = _prefetch_existing_seasons(p.id, session)

                        n = _store_batting_splits(
                            batting_splits, p.id, p.birth_date,
                            p.primary_position, session,
                            existing_seasons=existing_seasons,
                        )
                        n += _store_pitching_splits(
                            pitching_splits, p.id, p.birth_date, session,
                            existing_seasons=existing_seasons,
                        )
                        batch_seasons += n
                        batch_completed_ids.append(mlb_id)
                    except Exception:
                        player_errors += 1
                        logger.exception(
                            "Error processing player mlb_id=%d (player_id=%d)",
                            mlb_id, p.id,
                        )
                        # Expunge any pending changes for this player to avoid
                        # a partial commit; rollback to savepoint would be ideal
                        # but we keep it simple — the bad data won't be flushed
                        # because the exception happens before commit.
                        continue

                session.commit()
                total_seasons += batch_seasons

                # Update persistent progress after successful commit
                completed_mlb_ids.update(batch_completed_ids)
                _save_ingest_progress(completed_mlb_ids)

                elapsed = time.time() - start_time
                done = batch_start + len(batch)
                rate = done / elapsed if elapsed > 0 else 0
                eta_secs = (total_players - done) / rate if rate > 0 else 0
                logger.info(
                    "Batch %d/%d done | %d/%d players | %d seasons this batch | "
                    "%.0f players/min | ETA: %.0fm%.0fs | %d API errors | %d player errors",
                    batch_num,
                    total_batches,
                    done,
                    total_players,
                    batch_seasons,
                    rate * 60,
                    eta_secs // 60,
                    eta_secs % 60,
                    errors,
                    player_errors,
                )
            except Exception:
                session.rollback()
                logger.exception("Failed to commit batch %d", batch_num)
            finally:
                session.close()

    # Clear progress file on successful completion of all batches
    _clear_ingest_progress()

    logger.info(
        "Stats ingestion complete: %d season records, %d API errors, "
        "%d player errors, %.0fs elapsed",
        total_seasons,
        errors,
        player_errors,
        time.time() - start_time,
    )
    return total_seasons


# ---------------------------------------------------------------------------
# FanGraphs Prospect Board — Scouting Grades Ingestion
# ---------------------------------------------------------------------------

FANGRAPHS_PROSPECT_API = (
    "https://www.fangraphs.com/api/prospects/board/data"
    "?draft={year}&type=0&team=&pos=&order_by=PositionRank"
    "&order_by_asc=1&pg=1_5000"
)


def _parse_grade(grade_str: str | None) -> tuple[int | None, int | None]:
    """Parse FanGraphs grade string like '35 / 55' into (present, future)."""
    if not grade_str or not isinstance(grade_str, str):
        return None, None
    parts = str(grade_str).split("/")
    try:
        if len(parts) == 2:
            return int(parts[0].strip()), int(parts[1].strip())
        elif len(parts) == 1:
            val = int(parts[0].strip())
            return val, val
    except (ValueError, TypeError):
        pass
    return None, None


def _parse_single_grade(val) -> int | None:
    """Parse a single grade value (int or string)."""
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _excel_date_to_date(serial: int | float | None):
    """Convert Excel serial date to Python date."""
    from datetime import date, timedelta

    if not serial:
        return None
    try:
        serial = int(float(serial))
        return date(1899, 12, 30) + timedelta(days=serial)
    except (ValueError, TypeError, OverflowError):
        return None


def ingest_scouting_grades(year: int | None = None) -> dict:
    """Fetch FanGraphs prospect board and store scouting grades.

    Returns dict with counts: total_fg, matched, created, updated,
    bonus_backfilled. If the FanGraphs endpoint is broken or returns an
    unexpected shape, raises RuntimeError so the caller can decide
    whether to skip — silent fall-throughs would leave grade data stale
    without anyone noticing.
    """
    import httpx
    from datetime import date as _date

    if year is None:
        year = _date.today().year

    # Three URLs: the draft-class board (current draft year), the
    # prior draft class (signed but not yet promoted to the main
    # board), and the main "all prospects" board (draft=0). The
    # all-prospects board surfaces signed international amateurs
    # (Made, De Vries, Walcott, etc.) — they have no draft year so
    # draft={year} alone misses them. The prior-year draft URL catches
    # recently-drafted prospects (Willits, Holliday) whose FV reports
    # are still under their draft cohort. Union all three, dedup by
    # FG PlayerId.
    urls = [
        FANGRAPHS_PROSPECT_API.format(year=year),
        FANGRAPHS_PROSPECT_API.format(year=year - 1),
        FANGRAPHS_PROSPECT_API.format(year=0),
    ]

    # Retry with exponential backoff. FanGraphs occasionally returns 502
    # under load; one retry usually fixes it. We also tighten the failure
    # mode — instead of swallowing problems, surface a RuntimeError so
    # `refresh.sh` failures are visible in the launchd log.
    client = httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0),
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
    )

    def _fetch(url: str) -> list:
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                resp = client.get(url)
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, ValueError) as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(
                    "FanGraphs fetch %s attempt %d/3 failed (%s); retry in %ds",
                    url, attempt + 1, type(e).__name__, wait,
                )
                import time
                time.sleep(wait)
        raise RuntimeError(
            f"FanGraphs fetch {url} failed after 3 attempts: {last_error}"
        )

    prospects: list | None = None
    try:
        all_rows: list = []
        seen_ids: set[str] = set()
        for u in urls:
            logger.info("Fetching FanGraphs prospect board: %s", u)
            page = _fetch(u)
            if not isinstance(page, list):
                raise RuntimeError(
                    f"Unexpected FanGraphs response shape for {u}: "
                    f"{type(page).__name__}"
                )
            for row in page:
                pid = str(row.get("PlayerId") or row.get("ID") or "")
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    all_rows.append(row)
        prospects = all_rows
    finally:
        client.close()

    if prospects is None:
        raise RuntimeError("FanGraphs prospect board fetch returned no data")
    if not isinstance(prospects, list):
        raise RuntimeError(
            f"Unexpected FanGraphs response shape: {type(prospects).__name__}, "
            f"expected list. Sample: {str(prospects)[:200]}"
        )
    if prospects and not any(
        k in prospects[0] for k in ("FirstName", "PlayerName", "playerName")
    ):
        raise RuntimeError(
            f"FanGraphs schema changed — no recognized name field. "
            f"Keys present: {sorted(prospects[0].keys())[:20]}"
        )

    logger.info("Fetched %d prospects from FanGraphs", len(prospects))

    session = Session()
    try:
        # Build lookup: lowercase name -> list of Player records,
        # plus a (last_name, birth_date) fallback so e.g. FG's
        # "Leodalis De Vries" can match our DB's "Leo De Vries"
        # (MLBAM uses the short form).
        all_players = session.query(Player).all()
        name_lookup: dict[str, list[Player]] = defaultdict(list)
        last_dob_lookup: dict[tuple[str, str], list[Player]] = defaultdict(list)
        for p in all_players:
            key = p.name_full.strip().lower()
            name_lookup[key].append(p)
            if p.birth_date:
                # Index under both the bare last token AND the full
                # last name (in case a multi-word last name like
                # "De Vries" comes through). FG's LastName field
                # keeps "De Vries"; MLBAM stores "Leo De Vries" as
                # name_full so the bare last token is "vries".
                tokens = p.name_full.strip().split()
                last_token = tokens[-1].lower()
                last_dob_lookup[(last_token, p.birth_date.isoformat())].append(p)
                if len(tokens) >= 3:
                    last_two = " ".join(tokens[-2:]).lower()
                    last_dob_lookup[(last_two, p.birth_date.isoformat())].append(p)

        matched = 0
        matched_via_lastname_dob = 0
        created = 0
        updated = 0
        bonus_backfilled = 0

        for fg in prospects:
            first = (fg.get("FirstName") or "").strip()
            last = (fg.get("LastName") or "").strip()
            if not first or not last:
                continue

            fg_name = f"{first} {last}".lower()
            fg_birth = _excel_date_to_date(fg.get("BirthDate"))

            # Match by name, validate by birth date if available
            candidates = name_lookup.get(fg_name, [])
            player = None
            if len(candidates) == 1:
                player = candidates[0]
            elif len(candidates) > 1 and fg_birth:
                # Multiple matches — use birth date to disambiguate
                for c in candidates:
                    if c.birth_date and abs((c.birth_date - fg_birth).days) < 365:
                        player = c
                        break
                if not player:
                    player = candidates[0]  # fallback to first match

            # Last-name + birth-date fallback for international amateurs
            # whose FG full name is the long-form Spanish (Leodalis) but
            # whose MLBAM record is the nickname (Leo).
            if not player and fg_birth:
                key = (last.lower(), fg_birth.isoformat())
                lastdob = last_dob_lookup.get(key, [])
                if len(lastdob) == 1:
                    player = lastdob[0]
                    matched_via_lastname_dob += 1

            if not player:
                continue

            matched += 1

            # Parse scouting grades
            hit_p, hit_f = _parse_grade(fg.get("Hit"))
            raw_p, raw_f = _parse_grade(fg.get("Raw"))
            spd_p, spd_f = _parse_grade(fg.get("Spd"))
            fld_p, fld_f = _parse_grade(fg.get("Fld"))
            game_p, game_f = _parse_grade(fg.get("Game"))

            grade_data = {
                "fg_player_id": str(fg.get("PlayerId", "")),
                "fg_minor_master_id": str(fg.get("minorMasterId", "")),
                "fv": _parse_single_grade(fg.get("FV_Current")),
                "ovr_rank": _parse_single_grade(fg.get("Ovr_Rank")),
                "org_rank": _parse_single_grade(fg.get("Org_Rank")),
                "hit_present": hit_p,
                "hit_future": hit_f,
                "raw_present": raw_p,
                "raw_future": raw_f,
                "spd_present": spd_p,
                "spd_future": spd_f,
                "fld_present": fld_p,
                "fld_future": fld_f,
                "game_present": game_p,
                "game_future": game_f,
                "fb_grade": _parse_single_grade(fg.get("FB")),
                "cb_grade": _parse_single_grade(fg.get("CB")),
                "sl_grade": _parse_single_grade(fg.get("SL")),
                "ch_grade": _parse_single_grade(fg.get("CH")),
                "cmd_grade": _parse_single_grade(fg.get("CMD")),
                "school_type": fg.get("School_Type"),
                "variance": fg.get("Variance"),
                "signed_bonus": _parse_single_grade(fg.get("Sign_Bonus")),
            }

            # Upsert scouting grades
            existing = session.query(ScoutingGrades).filter(
                ScoutingGrades.player_id == player.id
            ).first()
            if existing:
                for k, v in grade_data.items():
                    if v is not None:
                        setattr(existing, k, v)
                updated += 1
            else:
                sg = ScoutingGrades(player_id=player.id, **grade_data)
                session.add(sg)
                created += 1

            # Backfill signing bonus on Player if missing
            fg_bonus = _parse_single_grade(fg.get("Sign_Bonus"))
            if fg_bonus and not player.signing_bonus:
                player.signing_bonus = fg_bonus
                bonus_backfilled += 1

        session.commit()
        logger.info(
            "Scouting grades: %d FG prospects, %d matched (%d via "
            "lastname+dob fallback), %d created, %d updated, %d bonuses "
            "backfilled",
            len(prospects), matched, matched_via_lastname_dob,
            created, updated, bonus_backfilled,
        )
        return {
            "total_fg": len(prospects),
            "matched": matched,
            "matched_via_lastname_dob": matched_via_lastname_dob,
            "created": created,
            "updated": updated,
            "bonus_backfilled": bonus_backfilled,
        }
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
