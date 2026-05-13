"""MLB outcome labeling — compute career value and classify MLBer/Star.

Since fWAR data from FanGraphs is not freely available via API, we compute
a WAR approximation from our existing MLB stats:

Batting WAR proxy:
  wRAA = ((wOBA - lgwOBA) / wOBA_scale) * PA
  replacement_runs = 20.0 * PA / 600
  positional_adj = POSITIONAL_ADJUSTMENT[pos] * PA / 600
  WAR_approx = (wRAA + replacement_runs + positional_adj) / RUNS_PER_WIN

Pitching WAR proxy:
  FIP_minus = (lgFIP - FIP) * IP / 9
  replacement_runs = 20.0 * IP / 200
  WAR_approx = (FIP_minus + replacement_runs) / RUNS_PER_WIN

These are simplified but directionally correct for classification purposes.
The thresholds (MLBer, Star) are calibrated against the approximation, not
exact fWAR, so internal consistency is what matters.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import select, func

from diamond_projections.config import MODEL_VERSION
from diamond_projections.db import Session
from diamond_projections.metrics import (
    BattingLine,
    PitchingLine,
    calc_fip,
    calc_woba,
    get_year_constants,
    LG_WOBA,
    WOBA_SCALE,
    FIP_CONSTANT,
)
from diamond_projections.models import (
    BattingStats,
    MLBOutcome,
    PitchingStats,
    Player,
    Season,
)

logger = logging.getLogger(__name__)

RUNS_PER_WIN = 10.0  # approximate

# Replacement-level baseline in "runs above replacement per 600 PA / 200 IP".
# The flat 20-run figure follows the FanGraphs framework where a team of
# replacement players would go ~.294. Era-adjustment: the gap is roughly
# proportional to the run environment, which we proxy via league wOBA
# relative to the ~2015-2024 average of 0.315. A high-offense year (lg_woba
# 0.325) gets a slightly larger replacement gap; a low-offense year gets
# less. Effect is small (~2-5% of replacement_runs) but eliminates drift
# across eras.
_REPLACEMENT_RUNS_BASE = 20.0
_LG_WOBA_BASELINE = 0.315
_LG_FIP_BASELINE = 4.10


def _era_scale_factor(lg_value: float, baseline: float) -> float:
    """Multiplier for replacement_runs in a given year's run environment."""
    if lg_value is None or lg_value <= 0:
        return 1.0
    return float(lg_value / baseline)


def _default_through_year() -> int:
    """Last season whose stats are considered final.

    An in-progress or just-completed season has incomplete careers and
    still-shifting stat corrections, so label them only after year rollover.
    """
    return datetime.utcnow().year - 1

# Positional adjustment to WAR proxy (runs above average per 600 PA, converted
# to WAR).  Values follow FanGraphs positional adjustment framework.
POSITIONAL_ADJUSTMENT: dict[str, float] = {
    "C": 1.25,    # +12.5 runs / 600 PA
    "SS": 0.75,   # +7.5 runs
    "2B": 0.30,   # +3.0 runs
    "CF": 0.25,   # +2.5 runs
    "3B": 0.20,   # +2.0 runs
    "LF": -0.75,  # -7.5 runs
    "RF": -0.75,  # -7.5 runs
    "1B": -1.25,  # -12.5 runs
    "DH": -1.75,  # -17.5 runs
}

# Default star-rate fallback when empirical computation is not possible.
_DEFAULT_STAR_RATE_BATTERS = 1.5
_DEFAULT_STAR_RATE_PITCHERS = 1.0

# Star qualifies via EITHER rate (top 15% of mature MLBers) OR career
# WAR floor — captures high-volume aces (Halladay, Darvish, Verlander)
# whose rate falls just below the rate threshold but who are obvious
# Stars by career value. Without this, pitcher Star is dominated by
# short-burst relievers (Aroldis Chapman 6.0 WAR/200IP) while ace
# starters get filtered out (Halladay 4.06, Darvish 3.27 — below the
# rate threshold). Floors picked to keep total Star rate near the
# targeted ~15% of MLBers.
_BAT_STAR_VOLUME_FLOOR = 20.0  # career WAR
_PITCH_STAR_VOLUME_FLOOR = 15.0  # career WAR

# Years after MLB debut before a career is considered "finished" for the
# purpose of estimating the Star-threshold cohort. Players whose careers are
# still in progress have WAR/rate numbers that haven't regressed to their
# long-run average, biasing the 85th-percentile threshold upward. This is
# SEPARATE from the MLBer-labeling rule — everyone who clears the MLBer bar
# is still labeled, we just don't let incomplete careers set the bar.
STAR_THRESHOLD_MATURITY_YEARS = 10
# Minimum size of the mature cohort before we trust it. If too few mature
# MLBers exist (e.g. for pitchers, historically thinner), fall back to the
# default rate to avoid a threshold built on a handful of careers.
_MIN_MATURE_COHORT = 20


def compute_star_threshold(
    outcomes: list[dict],
    percentile: float = 85.0,
) -> float:
    """Compute the WAR rate that corresponds to the top *percentile* of MLBers.

    Parameters
    ----------
    outcomes
        List of dicts with at least ``"war_rate"`` key for each qualifying
        MLBer.
    percentile
        Percentile threshold (default 85 = top 15%).

    Returns
    -------
    float
        The WAR rate at the given percentile, or the default fallback (1.5)
        if there are too few outcomes to compute a meaningful threshold.
    """
    if not outcomes:
        return _DEFAULT_STAR_RATE_BATTERS

    rates = [o["war_rate"] for o in outcomes if o.get("war_rate") is not None]
    if len(rates) < 10:
        return _DEFAULT_STAR_RATE_BATTERS

    threshold = float(np.percentile(rates, percentile))
    return threshold


def compute_batting_war_proxy(
    session,
    through_year: int | None = None,
) -> pd.DataFrame:
    """Compute career WAR proxy for all MLB batters.

    Uses per-year era adjustments via ``get_year_constants`` and applies
    positional and replacement-level adjustments. If ``through_year`` is
    given, MLB seasons strictly after that year are excluded.
    """
    stmt = (
        select(
            Season.player_id,
            Season.year,
            Season.position,
            BattingStats.pa,
            BattingStats.ab,
            BattingStats.hits,
            BattingStats.doubles,
            BattingStats.triples,
            BattingStats.home_runs,
            BattingStats.walks,
            BattingStats.strikeouts,
            BattingStats.hbp,
        )
        .join(Season.batting)
        .where(Season.level == "MLB")
    )
    if through_year is not None:
        stmt = stmt.where(Season.year <= through_year)
    rows = session.execute(stmt).all()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "position", "pa", "ab", "hits", "doubles",
        "triples", "home_runs", "walks", "strikeouts", "hbp",
    ])

    # Compute per-row wOBA
    def row_woba(r):
        bl = BattingLine(
            pa=int(r.pa or 0), ab=int(r.ab or 0), hits=int(r.hits or 0),
            doubles=int(r.doubles or 0), triples=int(r.triples or 0),
            home_runs=int(r.home_runs or 0), walks=int(r.walks or 0),
            strikeouts=int(r.strikeouts or 0), hbp=int(r.hbp or 0),
        )
        return calc_woba(bl)

    df["woba"] = df.apply(row_woba, axis=1)

    # Per-year league average wOBA (PA-weighted from actual data)
    def _pa_weighted_woba(g):
        total_pa = g["pa"].sum()
        if total_pa > 0:
            return (g["woba"] * g["pa"]).sum() / total_pa
        return get_year_constants(None)["lg_woba"]

    year_avgs = df.groupby("year")[["woba", "pa"]].apply(_pa_weighted_woba).to_dict()

    # Year-specific wOBA scale from get_year_constants
    df["lg_woba"] = df["year"].map(year_avgs)
    df["woba_scale"] = df["year"].apply(
        lambda y: get_year_constants(y)["woba_scale"]
    )

    # wRAA
    df["wraa"] = ((df["woba"] - df["lg_woba"]) / df["woba_scale"]) * df["pa"]

    # Replacement level, era-scaled by run environment.
    df["era_scale"] = df["lg_woba"].apply(
        lambda v: _era_scale_factor(v, _LG_WOBA_BASELINE)
    )
    df["replacement_runs"] = _REPLACEMENT_RUNS_BASE * (df["pa"] / 600) * df["era_scale"]

    # Positional adjustment
    df["pos_adj"] = df.apply(
        lambda r: POSITIONAL_ADJUSTMENT.get(r["position"], 0.0) * (r["pa"] / 600),
        axis=1,
    )

    # WAR proxy = (wRAA + replacement + positional) / RUNS_PER_WIN
    df["war_proxy"] = (df["wraa"] + df["replacement_runs"] + df["pos_adj"]) / RUNS_PER_WIN

    # Career aggregation
    career = df.groupby("player_id").agg(
        career_pa=("pa", "sum"),
        career_war=("war_proxy", "sum"),
        peak_war=("war_proxy", "max"),
        seasons=("year", "nunique"),
        first_mlb_year=("year", "min"),
        last_mlb_year=("year", "max"),
    ).reset_index()

    return career


def compute_pitching_war_proxy(
    session,
    through_year: int | None = None,
) -> pd.DataFrame:
    """Compute career WAR proxy for all MLB pitchers.

    Uses per-year era adjustments via ``get_year_constants`` and applies
    replacement-level adjustment. If ``through_year`` is given, MLB seasons
    strictly after that year are excluded.
    """
    stmt = (
        select(
            Season.player_id,
            Season.year,
            PitchingStats.ip,
            PitchingStats.hits_allowed,
            PitchingStats.earned_runs,
            PitchingStats.walks,
            PitchingStats.strikeouts,
            PitchingStats.home_runs_allowed,
        )
        .join(Season.pitching)
        .where(Season.level == "MLB")
    )
    if through_year is not None:
        stmt = stmt.where(Season.year <= through_year)
    rows = session.execute(stmt).all()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "ip", "hits_allowed", "earned_runs",
        "walks", "strikeouts", "home_runs_allowed",
    ])

    def row_fip(r):
        pl = PitchingLine(
            ip=float(r.ip or 0), hits_allowed=int(r.hits_allowed or 0),
            earned_runs=int(r.earned_runs or 0), walks=int(r.walks or 0),
            strikeouts=int(r.strikeouts or 0),
            home_runs_allowed=int(r.home_runs_allowed or 0),
        )
        return calc_fip(pl, year=int(r.year))

    df["fip"] = df.apply(row_fip, axis=1)

    # Per-year league average FIP (IP-weighted)
    def _ip_weighted_fip(g):
        total_ip = g["ip"].sum()
        if total_ip > 0:
            return (g["fip"] * g["ip"]).sum() / total_ip
        year_val = g["year"].iloc[0] if len(g) > 0 else None
        return get_year_constants(year_val)["fip_constant"] + 1.0

    year_avgs = df.groupby("year")[["fip", "ip"]].apply(_ip_weighted_fip).to_dict()

    df["lg_fip"] = df["year"].map(year_avgs)

    # Positive WAR = better than average (lower FIP)
    df["fip_minus_runs"] = (df["lg_fip"] - df["fip"]) * df["ip"] / 9

    # Replacement level, era-scaled by pitching run environment. For
    # pitching we INVERT the ratio — a high-FIP year means pitchers let
    # up more runs on average, so the replacement gap (in runs) is larger.
    df["era_scale"] = df["lg_fip"].apply(
        lambda v: _era_scale_factor(v, _LG_FIP_BASELINE)
    )
    df["replacement_runs"] = _REPLACEMENT_RUNS_BASE * (df["ip"] / 200) * df["era_scale"]

    # WAR proxy = (FIP_minus + replacement) / RUNS_PER_WIN
    df["war_proxy"] = (df["fip_minus_runs"] + df["replacement_runs"]) / RUNS_PER_WIN

    career = df.groupby("player_id").agg(
        career_ip=("ip", "sum"),
        career_war=("war_proxy", "sum"),
        peak_war=("war_proxy", "max"),
        seasons=("year", "nunique"),
        first_mlb_year=("year", "min"),
        last_mlb_year=("year", "max"),
    ).reset_index()

    return career


def label_outcomes(through_year: int | None = None) -> dict:
    """Compute WAR proxies and label all players with MLB outcomes.

    Parameters
    ----------
    through_year
        Last MLB season to include in career aggregates. Seasons strictly
        after this year are excluded. If ``None``, defaults to the previous
        calendar year (see ``_default_through_year``). Labeling an
        in-progress season corrupts thresholds and produces phantom MLBers,
        so the default is conservative.

    MLBer thresholds:
      Batters: 2+ career WAR proxy AND 500+ career PA
      Pitchers: 2+ career WAR proxy AND 200+ career IP

    Star thresholds (top ~15% of MLBers by rate):
      Dynamically computed via ``compute_star_threshold`` with a fallback
      of 1.5 WAR/600PA for batters and 1.0 WAR/200IP for pitchers.

    Returns summary stats.
    """
    if through_year is None:
        through_year = _default_through_year()
    logger.info("Labeling outcomes using MLB seasons through %d", through_year)

    session = Session()
    now = datetime.utcnow()

    try:
        logger.info("Computing batting WAR proxies...")
        bat_career = compute_batting_war_proxy(session, through_year=through_year)
        logger.info("Computed batting career stats for %d players", len(bat_career))

        logger.info("Computing pitching WAR proxies...")
        pitch_career = compute_pitching_war_proxy(session, through_year=through_year)
        logger.info("Computed pitching career stats for %d players", len(pitch_career))

        # Clear existing outcomes
        session.query(MLBOutcome).delete()

        # -----------------------------------------------------------------
        # Empirically compute star thresholds from qualifying MLBers.
        #
        # Restrict the threshold cohort to players whose MLB careers have
        # had time to regress to their long-run mean — otherwise a
        # still-developing 26-year-old with a hot 500 PA drags the 85th
        # percentile of the rate distribution upward and the Star bar ends
        # up unreachable. See STAR_THRESHOLD_MATURITY_YEARS.
        # -----------------------------------------------------------------
        mature_debut_cutoff = through_year - STAR_THRESHOLD_MATURITY_YEARS

        # Batter star threshold
        bat_mlber_outcomes_all = []
        bat_mlber_outcomes_mature = []
        for _, row in bat_career.iterrows():
            if row["career_war"] >= 2.0 and row["career_pa"] >= 500:
                war_rate = (
                    row["career_war"] / (row["career_pa"] / 600)
                    if row["career_pa"] > 0
                    else 0
                )
                entry = {"war_rate": war_rate}
                bat_mlber_outcomes_all.append(entry)
                if int(row["first_mlb_year"]) <= mature_debut_cutoff:
                    bat_mlber_outcomes_mature.append(entry)

        if len(bat_mlber_outcomes_mature) >= _MIN_MATURE_COHORT:
            bat_star_threshold = compute_star_threshold(
                bat_mlber_outcomes_mature, percentile=85.0,
            )
            bat_threshold_source = (
                f"mature cohort (debut ≤ {mature_debut_cutoff}, "
                f"n={len(bat_mlber_outcomes_mature)})"
            )
        else:
            bat_star_threshold = compute_star_threshold(
                bat_mlber_outcomes_all, percentile=85.0,
            )
            bat_threshold_source = (
                f"full pool — mature cohort too small "
                f"({len(bat_mlber_outcomes_mature)} < {_MIN_MATURE_COHORT})"
            )
        logger.info(
            "Batter star threshold (85th pct): %.3f WAR/600PA "
            "[%s, full pool n=%d]",
            bat_star_threshold, bat_threshold_source,
            len(bat_mlber_outcomes_all),
        )

        # Pitcher star threshold
        pitch_mlber_outcomes_all = []
        pitch_mlber_outcomes_mature = []
        for _, row in pitch_career.iterrows():
            if row["career_war"] >= 2.0 and row["career_ip"] >= 200:
                war_rate = (
                    row["career_war"] / (row["career_ip"] / 200)
                    if row["career_ip"] > 0
                    else 0
                )
                entry = {"war_rate": war_rate}
                pitch_mlber_outcomes_all.append(entry)
                if int(row["first_mlb_year"]) <= mature_debut_cutoff:
                    pitch_mlber_outcomes_mature.append(entry)

        if len(pitch_mlber_outcomes_mature) >= _MIN_MATURE_COHORT:
            pitch_star_threshold = compute_star_threshold(
                pitch_mlber_outcomes_mature, percentile=85.0,
            )
            pitch_threshold_source = (
                f"mature cohort (debut ≤ {mature_debut_cutoff}, "
                f"n={len(pitch_mlber_outcomes_mature)})"
            )
        elif len(pitch_mlber_outcomes_all) < 10:
            pitch_star_threshold = _DEFAULT_STAR_RATE_PITCHERS
            pitch_threshold_source = "default (too few MLBer pitchers)"
        else:
            pitch_star_threshold = compute_star_threshold(
                pitch_mlber_outcomes_all, percentile=85.0,
            )
            pitch_threshold_source = (
                f"full pool — mature cohort too small "
                f"({len(pitch_mlber_outcomes_mature)} < {_MIN_MATURE_COHORT})"
            )
        logger.info(
            "Pitcher star threshold (85th pct): %.3f WAR/200IP "
            "[%s, full pool n=%d]",
            pitch_star_threshold, pitch_threshold_source,
            len(pitch_mlber_outcomes_all),
        )

        # -----------------------------------------------------------------
        # Build lookups keyed by player_id. Each player is classified as
        # batter or pitcher by dominant volume (Phase 2: dropped the
        # two-way special case — the YOUNG cap excludes Ohtani-class from
        # the prospects table anyway, and only Ohtani ever cleared the
        # historical-pool two-way threshold). Pitchers with NL-batting
        # PAs are picked up as pitchers via the volume comparison.
        # -----------------------------------------------------------------
        bat_rows: dict[int, pd.Series] = {
            int(r["player_id"]): r for _, r in bat_career.iterrows()
        }
        pitch_rows: dict[int, pd.Series] = {
            int(r["player_id"]): r for _, r in pitch_career.iterrows()
        }

        def _primary_role(pid: int) -> str:
            b = bat_rows.get(pid)
            p = pitch_rows.get(pid)
            if b is not None and p is None:
                return "batter"
            if p is not None and b is None:
                return "pitcher"
            # Both sides present: pick primary by volume.
            # 1 IP ~ 4.3 PA for a starter; treat 1 IP ~ 3 PA for the
            # volume comparison so an NL pitcher's incidental PAs
            # don't outweigh their pitching workload.
            bat_pa = int(b["career_pa"])
            ip = float(p["career_ip"])
            if bat_pa >= ip * 3:
                return "batter"
            return "pitcher"

        all_pids = set(bat_rows) | set(pitch_rows)

        # -----------------------------------------------------------------
        # Label every player once, with appropriate logic for their role.
        # -----------------------------------------------------------------
        n_mlber_bat = n_star_bat = 0
        n_mlber_pitch = n_star_pitch = 0

        for pid in all_pids:
            b = bat_rows.get(pid)
            p = pitch_rows.get(pid)
            role = _primary_role(pid)

            if role == "batter":
                bat_war = float(b["career_war"])
                career_pa = int(b["career_pa"])
                peak_war = float(b["peak_war"])

                is_mlber = bool(bat_war >= 2.0 and career_pa >= 500)
                war_rate = bat_war / (career_pa / 600) if career_pa > 0 else 0
                # Hitter Star = volume-only (Step 9.1, mirroring the
                # pitcher fix in Step 8.1). Rate-OR-volume admitted
                # short-career rate-only Stars (Mike Piazza-type
                # peaks, Jose Reyes-type early-prime stars who broke
                # down) which are inherently harder to project from
                # MiLB stats than 20+-WAR career Stars. Volume-only
                # makes the Star set MiLB-predictable.
                is_star = bool(
                    is_mlber and bat_war >= _BAT_STAR_VOLUME_FLOOR
                )

                if is_mlber:
                    n_mlber_bat += 1
                if is_star:
                    n_star_bat += 1

                session.add(MLBOutcome(
                    player_id=pid,
                    career_pa=career_pa,
                    career_war=bat_war,
                    peak_season_war=peak_war,
                    is_mlber=is_mlber,
                    is_star=is_star,
                    model_version=MODEL_VERSION,
                    computed_at=now,
                ))

            else:  # pitcher
                pitch_war = float(p["career_war"])
                career_ip_val = float(p["career_ip"])
                peak_war = float(p["peak_war"])

                is_mlber = bool(pitch_war >= 2.0 and career_ip_val >= 200)
                # Pitcher Star = VOLUME-only (Step 8 — pitcher AUC
                # improvements). The earlier rate-OR-volume admitted
                # both Aroldis Chapman (28 WAR rate-route, short
                # reliever career) and Halladay (36 WAR volume-route,
                # long starter career). Reliever Stars are inherently
                # harder to predict from MiLB stats — their elite rate
                # emerges late from bullpen velocity gains. Starter
                # Stars are more predictable. Volume-only makes the
                # Star set more MiLB-predictable. Floor stays at 15.
                is_star = bool(
                    is_mlber and pitch_war >= _PITCH_STAR_VOLUME_FLOOR
                )

                if is_mlber:
                    n_mlber_pitch += 1
                if is_star:
                    n_star_pitch += 1

                session.add(MLBOutcome(
                    player_id=pid,
                    career_ip=career_ip_val,
                    career_war=pitch_war,
                    peak_season_war=peak_war,
                    is_mlber=is_mlber,
                    is_star=is_star,
                    model_version=MODEL_VERSION,
                    computed_at=now,
                ))

        # -----------------------------------------------------------------
        # Never-reached-MLB labeling pass (audit fix 2026-05-12).
        #
        # The MLB-reaching loop above only labels players who had at least
        # one MLB season. Drafted-with-seasons players who never reached
        # MLB get no `mlb_outcomes` row at all — so `has_outcome=False`,
        # which excludes them from the walk-forward holdout AND from the
        # comp pool. That structural bias made the published AUC measure
        # discrimination among MLB-reaching players only (12-16% of the
        # cohort) and meant the comp pool had 0% never-reached comps.
        #
        # Fix: insert `is_mlber=False` rows for every drafted-with-seasons
        # player whose first pro year is far enough back that their non-
        # arrival in MLB is a settled outcome. Default gate: 8 years
        # post-first-pro-season. A 2018 draftee whose first pro season was
        # 2018 is settled by 2026; a 2024 draftee is not.
        # -----------------------------------------------------------------
        from sqlalchemy import func as _f
        from diamond_projections.models import (
            Player as _Player, Season as _Season,
            BattingStats as _Bat, PitchingStats as _Pit,
        )
        _NEVER_REACHED_MATURITY_YEARS = 8

        # Players with at least one batting OR pitching season row, and
        # their earliest pro year. Excludes players who reached MLB
        # (those are already in `all_pids` from the loop above).
        first_pro = dict(session.execute(
            select(
                _Season.player_id,
                _f.min(_Season.year).label("first_year"),
            ).group_by(_Season.player_id)
        ).all())
        # Restrict to players with actual stat rows (excludes coaches /
        # roster entries that somehow got a Season row but no stats).
        with_bat = set(r[0] for r in session.execute(
            select(_Season.player_id)
            .join(_Bat, _Bat.season_id == _Season.id)
            .group_by(_Season.player_id)
        ).all())
        with_pit = set(r[0] for r in session.execute(
            select(_Season.player_id)
            .join(_Pit, _Pit.season_id == _Season.id)
            .group_by(_Season.player_id)
        ).all())
        with_stats = with_bat | with_pit
        mature_cutoff = through_year - _NEVER_REACHED_MATURITY_YEARS

        never_reached = (with_stats - all_pids)
        n_never_reached = 0
        for pid in never_reached:
            fp = first_pro.get(pid)
            if fp is None or fp > mature_cutoff:
                continue  # not mature yet — leave unlabeled
            session.add(MLBOutcome(
                player_id=pid,
                career_pa=0, career_ip=0.0,
                career_war=0.0, peak_season_war=0.0,
                is_mlber=False, is_star=False,
                model_version=MODEL_VERSION,
                computed_at=now,
            ))
            n_never_reached += 1
        logger.info(
            "Never-reached-MLB labeled: %d players (first_pro_year ≤ %d, "
            "8y maturity gate)",
            n_never_reached, mature_cutoff,
        )

        session.commit()

        summary = {
            "total_batters": len(bat_career),
            "total_pitchers": len(pitch_career),
            "mlber_batters": n_mlber_bat,
            "star_batters": n_star_bat,
            "mlber_pitchers": n_mlber_pitch,
            "star_pitchers": n_star_pitch,
            "never_reached_labeled": n_never_reached,
            "bat_star_threshold": bat_star_threshold,
            "pitch_star_threshold": pitch_star_threshold,
            "bat_threshold_source": bat_threshold_source,
            "pitch_threshold_source": pitch_threshold_source,
            "through_year": through_year,
            "mature_debut_cutoff": mature_debut_cutoff,
        }

        logger.info(
            "Outcomes labeled: %d MLBer batters (%d stars), %d MLBer pitchers (%d stars), %d never-reached busts",
            n_mlber_bat, n_star_bat, n_mlber_pitch, n_star_pitch,
            n_never_reached,
        )

        return summary

    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
