"""Client for the MLB Stats API (statsapi.mlb.com).

Provides both sync and async methods to fetch player biographical data and
season-by-season batting/pitching stats across all affiliated levels and MLB.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date
from typing import Any

import httpx

from diamond_projections.config import MLB_STATS_API_BASE

logger = logging.getLogger(__name__)

# Map MLB Stats API sport IDs to our level codes
SPORT_IDS = {
    1: "MLB",
    11: "AAA",
    12: "AA",
    13: "A+",
    14: "A",
    16: "Rookie",  # complex leagues (FCL/ACL/DSL)
    22: "College",  # NCAA Division I
    23: "College",  # NCAA Division II/III, NAIA, JUCO
}

ALL_SPORT_IDS = list(SPORT_IDS.keys())

# Default concurrency: how many simultaneous requests to the API
DEFAULT_CONCURRENCY = 20

# Circuit breaker settings
CIRCUIT_FAILURE_THRESHOLD = 10
CIRCUIT_RECOVERY_TIMEOUT = 60.0  # seconds


class CircuitOpenError(Exception):
    """Raised when the circuit breaker is open and requests are blocked."""


class CircuitBreaker:
    """Simple circuit breaker to avoid hammering a failing API.

    States:
    - closed: requests flow normally.
    - open: all requests immediately fail with CircuitOpenError.
    - half-open: one probe request is allowed through to test recovery.
    """

    def __init__(
        self,
        failure_threshold: int = CIRCUIT_FAILURE_THRESHOLD,
        recovery_timeout: float = CIRCUIT_RECOVERY_TIMEOUT,
    ):
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._state = "closed"  # "closed" | "open" | "half-open"
        self._lock = asyncio.Lock()

    @property
    def state(self) -> str:
        return self._state

    async def check(self) -> None:
        """Check whether a request is allowed. Raises CircuitOpenError if not."""
        async with self._lock:
            if self._state == "closed":
                return

            if self._state == "open":
                assert self._opened_at is not None
                elapsed = time.monotonic() - self._opened_at
                if elapsed >= self._recovery_timeout:
                    logger.info("Circuit breaker entering half-open state")
                    self._state = "half-open"
                    return
                raise CircuitOpenError(
                    f"Circuit open — {self._recovery_timeout - elapsed:.1f}s "
                    f"until next probe"
                )

            # half-open: allow the single probe request through
            return

    async def record_success(self) -> None:
        async with self._lock:
            self._consecutive_failures = 0
            if self._state == "half-open":
                logger.info("Circuit breaker closing (probe succeeded)")
            self._state = "closed"
            self._opened_at = None

    async def record_failure(self) -> None:
        async with self._lock:
            self._consecutive_failures += 1

            if self._state == "half-open":
                logger.warning("Circuit breaker re-opening (probe failed)")
                self._state = "open"
                self._opened_at = time.monotonic()
                return

            if self._consecutive_failures >= self._failure_threshold:
                logger.warning(
                    "Circuit breaker opening after %d consecutive failures",
                    self._consecutive_failures,
                )
                self._state = "open"
                self._opened_at = time.monotonic()


class MLBStatsClient:
    """Synchronous client — used for player discovery (few requests)."""

    def __init__(self, base_url: str = MLB_STATS_API_BASE, delay: float = 0.1):
        self.base_url = base_url
        self.delay = delay
        self._client = httpx.Client(timeout=30.0)

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict:
        url = f"{self.base_url}/{endpoint}"
        time.sleep(self.delay)
        resp = self._client.get(url, params=params or {})
        resp.raise_for_status()
        return resp.json()

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def search_players(self, season: int, sport_ids: list[int] | None = None) -> list[dict]:
        sport_ids = sport_ids or ALL_SPORT_IDS
        all_players: list[dict] = []
        for sport_id in sport_ids:
            logger.info("Fetching roster for season=%d sport=%d", season, sport_id)
            data = self._get(f"sports/{sport_id}/players", {"season": season})
            players = data.get("people", [])
            all_players.extend(players)
            logger.info("  got %d players", len(players))
        return all_players

    def get_draft(self, year: int) -> list[dict]:
        data = self._get(f"draft/{year}")
        rounds = data.get("drafts", {}).get("rounds", [])
        picks = []
        for rnd in rounds:
            picks.extend(rnd.get("picks", []))
        return picks


class AsyncMLBStatsClient:
    """Async client with semaphore-based concurrency control for bulk stat fetching."""

    def __init__(
        self,
        base_url: str = MLB_STATS_API_BASE,
        concurrency: int = DEFAULT_CONCURRENCY,
    ):
        self.base_url = base_url
        self._semaphore = asyncio.Semaphore(concurrency)
        self._client = httpx.AsyncClient(
            timeout=30.0,
            limits=httpx.Limits(
                max_connections=concurrency + 5,
                max_keepalive_connections=concurrency,
            ),
        )
        self._request_count = 0
        self._circuit = CircuitBreaker()

    async def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict:
        url = f"{self.base_url}/{endpoint}"
        last_err: Exception | None = None
        for attempt in range(3):
            # Check circuit breaker before each attempt
            await self._circuit.check()

            wait = 2 ** attempt
            # Acquire semaphore only for the actual request, release between retries
            async with self._semaphore:
                try:
                    resp = await self._client.get(url, params=params or {})
                    resp.raise_for_status()
                    self._request_count += 1
                    await self._circuit.record_success()
                    return resp.json()
                except (httpx.HTTPError, httpx.TimeoutException) as e:
                    # Broaden the catch from HTTPStatusError + ConnectError +
                    # ReadTimeout to all httpx errors so transient
                    # RemoteProtocolError / WriteTimeout etc. don't escape
                    # the retry loop and surface as a confusing crash up
                    # the call chain. Audit fix 2026-05-03.
                    await self._circuit.record_failure()
                    last_err = e
                    if attempt == 2:
                        raise
                    logger.warning("Retry %d for %s: %s", attempt + 1, endpoint, e)

            # Sleep *outside* the semaphore so other requests can proceed
            await asyncio.sleep(wait)

        # Defensive: the loop should always either return or raise. If we
        # somehow exit normally, surface a descriptive error rather than
        # implicitly returning None and crashing the caller's unpack.
        raise RuntimeError(
            f"_get exhausted retries for {endpoint} without success; "
            f"last error: {last_err}"
        )

    async def close(self):
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def get_player_stats(
        self,
        player_id: int,
        stat_group: str = "hitting",
        stat_type: str = "yearByYear",
        sport_id: int | None = None,
        season: int | None = None,
    ) -> list[dict]:
        # Single-year fetches use stats=season&season=YYYY rather than
        # yearByYear; the response carries one split per (year, level)
        # instead of the player's full career, which is what daily
        # in-season refresh wants. The MLB API returns no splits when
        # season= is paired with stats=yearByYear, so we override.
        if season is not None:
            stat_type = "season"
        params: dict[str, Any] = {"stats": stat_type, "group": stat_group}
        if sport_id is not None:
            params["sportId"] = sport_id
        if season is not None:
            params["season"] = season
        data = await self._get(f"people/{player_id}/stats", params)
        splits = []
        for stat_block in data.get("stats", []):
            splits.extend(stat_block.get("splits", []))
        return splits

    async def get_player_game_logs(
        self,
        player_id: int,
        season: int,
        stat_group: str = "hitting",
        sport_id: int | None = None,
    ) -> list[dict]:
        """Fetch one-row-per-game logs for a player+season+level.

        Tier 6B #12. The MLB Stats API ``stats=gameLog`` endpoint
        returns one split per game played, with a daily ``date``
        field. Useful as a primitive for:
          * Sub-60s daily ingest — pull only games newer than the
            last seen game-date instead of refetching the season
            aggregate.
          * Rolling 30-day form metrics on cards.

        The current daily refresh does not use this path yet — it
        would need a per-game storage table or an aggregator that
        rebuilds the season totals from gameLogs. Shipped as a
        primitive so the ingestion overhaul has a building block.
        """
        params: dict[str, Any] = {
            "stats": "gameLog",
            "group": stat_group,
            "season": season,
        }
        if sport_id is not None:
            params["sportId"] = sport_id
        data = await self._get(f"people/{player_id}/stats", params)
        splits: list[dict] = []
        for stat_block in data.get("stats", []):
            splits.extend(stat_block.get("splits", []))
        return splits

    async def get_player_all_stats(
        self,
        player_id: int,
        season: int | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Fetch hitting and pitching stats across ALL levels concurrently.

        The MLB Stats API requires a separate sportId per request for MiLB data.
        We fire off requests for each sport level in parallel.

        When ``season`` is set, the response is filtered to that single
        season — the daily-refresh path (CLAUDE.md Tier 6B #6).
        """
        tasks = []
        for sport_id in ALL_SPORT_IDS:
            tasks.append(self.get_player_stats(
                player_id, stat_group="hitting",
                sport_id=sport_id, season=season,
            ))
            tasks.append(self.get_player_stats(
                player_id, stat_group="pitching",
                sport_id=sport_id, season=season,
            ))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        batting: list[dict] = []
        pitching: list[dict] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                continue
            if i % 2 == 0:  # even = hitting
                batting.extend(result)
            else:  # odd = pitching
                pitching.extend(result)
        return batting, pitching


def parse_height_to_inches(height_str: str | None) -> int | None:
    if not height_str:
        return None
    try:
        parts = height_str.replace('"', "").replace("'", " ").split()
        feet = int(parts[0])
        inches = int(parts[1]) if len(parts) > 1 else 0
        return feet * 12 + inches
    except (ValueError, IndexError):
        return None


def parse_birth_date(date_str: str | None) -> date | None:
    if not date_str:
        return None
    try:
        return date.fromisoformat(date_str)
    except ValueError:
        return None
