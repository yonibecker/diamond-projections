"""CLI entry point for Diamond Projections pipeline (WTS-style comp engine)."""

from __future__ import annotations

import asyncio
import logging
import sys

import click
import pandas as pd

from diamond_projections.config import (
    DATABASE_URL,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONCURRENCY,
    DEFAULT_SEASON_END,
    DEFAULT_SEASON_START,
    DEFAULT_TOP_N,
    MODEL_VERSION,
)

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
def cli(verbose: bool):
    """Diamond Projections — baseball prospect projection pipeline."""
    _setup_logging(verbose)


# ===========================================================================
# Database / ingest
# ===========================================================================
@cli.command()
def init_db():
    """Create all database tables."""
    from diamond_projections.db import engine
    from diamond_projections.models import Base

    click.echo(f"Initializing database: {DATABASE_URL}")
    Base.metadata.create_all(engine)
    click.echo("Done — all tables created.")


@cli.command()
@click.option("--start", type=int, required=True, help="First season (e.g. 2005).")
@click.option("--end", type=int, required=True, help="Last season (inclusive).")
@click.option("--dry-run", is_flag=True, help="Print what would be done.")
def ingest_players(start: int, end: int, dry_run: bool):
    """Discover and store players across all affiliated levels for a range of seasons."""
    from diamond_projections.api_client import MLBStatsClient
    from diamond_projections.ingest import ingest_players as _ingest

    seasons = list(range(start, end + 1))
    if dry_run:
        click.echo(f"[DRY RUN] Would ingest players for {len(seasons)} seasons: {start}-{end}")
        return

    with MLBStatsClient() as client:
        with click.progressbar(seasons, label="Ingesting players", show_pos=True) as bar:
            for season in bar:
                try:
                    count = _ingest(season, client=client)
                    logger.info("Season %d: %d players upserted", season, count)
                except Exception:
                    logger.exception("Failed season %d — skipping", season)
    click.echo("Player ingestion complete.")


@cli.command()
@click.option("--start", type=int, required=True, help="First draft year.")
@click.option("--end", type=int, required=True, help="Last draft year (inclusive).")
@click.option("--dry-run", is_flag=True)
def ingest_draft(start: int, end: int, dry_run: bool):
    """Fetch draft round, pick, and signing bonus for drafted players."""
    from diamond_projections.api_client import MLBStatsClient
    from diamond_projections.ingest import ingest_draft as _ingest_draft

    years = list(range(start, end + 1))
    if dry_run:
        click.echo(f"[DRY RUN] Would ingest draft data for {len(years)} years: {start}-{end}")
        return

    total = 0
    with MLBStatsClient() as client:
        with click.progressbar(years, label="Ingesting draft data", show_pos=True) as bar:
            for year in bar:
                try:
                    total += _ingest_draft(year, client=client)
                except Exception:
                    logger.exception("Failed year %d — skipping", year)
    click.echo(f"Draft ingestion complete — {total} players updated.")


@cli.command("ingest-scouting")
@click.option("--year", type=int, default=2024, help="Draft year for FanGraphs prospect board.")
@click.option("--dry-run", is_flag=True)
def ingest_scouting(year: int, dry_run: bool):
    """Fetch FanGraphs prospect board scouting grades and match to players."""
    from diamond_projections.db import engine
    from diamond_projections.ingest import ingest_scouting_grades
    from diamond_projections.models import Base

    Base.metadata.create_all(engine)
    if dry_run:
        click.echo(f"[DRY RUN] Would fetch FanGraphs prospect board (year={year})")
        return

    click.echo(f"Fetching FanGraphs prospect board (year={year})...")
    result = ingest_scouting_grades(year=year)
    click.echo(f"\nFanGraphs prospects fetched: {result['total_fg']}")
    click.echo(f"  Matched to DB players:    {result['matched']}")
    click.echo(f"  Scouting grades created:  {result['created']}")
    click.echo(f"  Scouting grades updated:  {result['updated']}")
    click.echo(f"  Signing bonuses backfilled: {result['bonus_backfilled']}")


@cli.command()
@click.option("--start", type=int, default=None,
              help="First season to ingest. With --end, fetches each year "
                   "individually so daily refreshes only pull current-year "
                   "data. Omit both for the legacy full-career fetch.")
@click.option("--end", type=int, default=None,
              help="Last season to ingest (inclusive). Defaults to --start.")
@click.option("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
@click.option("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
@click.option("--active-lookback", type=int, default=5,
              help="Daily-refresh only: restrict candidate players to "
                   "those with Season rows in the last N years. Defaults "
                   "to 5; set 0 to disable filtering. Drops 50k-pool "
                   "down to ~10k for the cloud daily refresh.")
@click.option("--dry-run", is_flag=True)
def ingest_stats(start: int | None, end: int | None,
                 concurrency: int, batch_size: int,
                 active_lookback: int, dry_run: bool):
    """Pull batting & pitching stats for all stored players.

    Default (no --start/--end): full-career yearByYear fetch, skipping
    players already in the DB. The bootstrap path used by ingest-all.

    With --start [--end]: per-year filtered fetch covering each year
    in [start, end]. Skips none of the existing players — every active
    player's stats for the target year(s) are refetched and upserted.
    The path called by scripts/refresh.sh on the daily cadence
    (CLAUDE.md Tier 6B #6).
    """
    from diamond_projections.ingest import ingest_stats_async

    if start is not None and end is None:
        end = start
    if end is not None and start is None:
        start = end

    if dry_run:
        if start is not None:
            click.echo(f"[DRY RUN] Would ingest stats for years "
                       f"{start}-{end} (concurrency={concurrency})")
        else:
            click.echo(f"[DRY RUN] Would ingest stats (concurrency={concurrency})")
        return

    if start is not None:
        total = 0
        for year in range(start, end + 1):
            click.echo(f"Ingesting season={year} stats "
                       f"(concurrency={concurrency})...")
            total += asyncio.run(ingest_stats_async(
                concurrency=concurrency, batch_size=batch_size,
                target_year=year,
                active_years_lookback=active_lookback,
            ))
        click.echo(f"Done — {total} season records created across "
                   f"{end - start + 1} year(s).")
    else:
        click.echo(f"Ingesting stats (concurrency={concurrency})...")
        total = asyncio.run(ingest_stats_async(
            concurrency=concurrency, batch_size=batch_size,
        ))
        click.echo(f"Done — {total} season records created.")


@cli.command()
@click.option("--start", type=int, default=DEFAULT_SEASON_START)
@click.option("--end", type=int, default=DEFAULT_SEASON_END)
@click.option("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
@click.option("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
@click.option("--dry-run", is_flag=True)
def ingest_all(start: int, end: int, concurrency: int, batch_size: int, dry_run: bool):
    """Full pipeline: init DB, ingest players, then ingest all stats."""
    from diamond_projections.api_client import MLBStatsClient
    from diamond_projections.db import engine
    from diamond_projections.ingest import ingest_players as _ingest_players
    from diamond_projections.ingest import ingest_stats_async
    from diamond_projections.models import Base

    seasons = list(range(start, end + 1))
    if dry_run:
        click.echo(f"[DRY RUN] Would run full ingest pipeline")
        return

    click.echo(f"Initializing database: {DATABASE_URL}")
    Base.metadata.create_all(engine)
    click.echo(f"\n--- Ingesting players ({start}-{end}) ---")
    with MLBStatsClient() as client:
        with click.progressbar(seasons, label="Ingesting players", show_pos=True) as bar:
            for season in bar:
                try:
                    _ingest_players(season, client=client)
                except Exception:
                    logger.exception("Failed season %d — skipping", season)

    click.echo(f"\n--- Ingesting stats (concurrency={concurrency}) ---")
    total = asyncio.run(ingest_stats_async(concurrency=concurrency, batch_size=batch_size))
    click.echo(f"\nDone — {total} season records created.")


@cli.command()
def db_info():
    """Show database summary statistics."""
    from sqlalchemy import func, select

    from diamond_projections.db import Session
    from diamond_projections.models import (
        BattingStats, LeagueSeasonFactor, PitchingStats, Player, Season,
    )

    session = Session()
    try:
        players = session.execute(select(func.count(Player.id))).scalar()
        seasons = session.execute(select(func.count(Season.id))).scalar()
        batting = session.execute(select(func.count(BattingStats.id))).scalar()
        pitching = session.execute(select(func.count(PitchingStats.id))).scalar()
        league_factors = session.execute(select(func.count(LeagueSeasonFactor.id))).scalar()

        click.echo(f"Players:              {players:>8,}")
        click.echo(f"Season records:       {seasons:>8,}")
        click.echo(f"Batting stats:        {batting:>8,}")
        click.echo(f"Pitching stats:       {pitching:>8,}")
        click.echo(f"League-season factors:{league_factors:>8,}")

        level_counts = session.execute(
            select(Season.level, func.count(Season.id))
            .group_by(Season.level)
            .order_by(func.count(Season.id).desc())
        ).all()
        if level_counts:
            click.echo("\nSeason records by level:")
            for level, count in level_counts:
                click.echo(f"  {level or 'None':>10s}: {count:>8,}")
    finally:
        session.close()


# ===========================================================================
# MiLBe (per-league × per-season factors)
# ===========================================================================
@cli.command("compute-league-factors")
@click.option("--version", default="v2")
@click.option("--as-of-year", type=int, default=None,
              help="Restrict the WLS fit to seasons with year ≤ this cutoff. "
                   "Primarily for walk-forward validation experiments.")
@click.option("--balance-directions/--no-balance-directions", default=True,
              help="Upweight minority-direction transitions per edge so "
                   "promotions and demotions contribute comparable weight. "
                   "Corrects low-level survivorship bias. Disable for A/B.")
def compute_league_factors_cmd(version: str, as_of_year: int | None,
                               balance_directions: bool):
    """Compute per-(league, year) MiLBe factors (WTS-style)."""
    from diamond_projections.db import engine
    from diamond_projections.milbe import (
        run_league_season_engine,
        save_league_season_factors,
    )
    from diamond_projections.models import Base

    Base.metadata.create_all(engine)

    if as_of_year is not None:
        click.echo(f"Computing MiLBe factors (as of {as_of_year})...")
    else:
        click.echo("Computing per-league × per-season MiLBe factors...")
    click.echo(f"  direction balancing: {balance_directions}")
    result = run_league_season_engine(
        as_of_year=as_of_year,
        balance_directions=balance_directions,
    )

    for kind in ("batting", "pitching"):
        factors = result.get(f"{kind}_factors", {})
        stats = result["cell_stats"].get(kind, {})
        if not factors:
            continue
        fallbacks = sum(1 for i in stats.values() if i.get("is_fallback"))
        click.echo(f"\n{kind.upper()}: {len(factors)} cells ({fallbacks} fallbacks)")

        rows = sorted(factors.items(), key=lambda x: x[1])
        click.echo("  Hardest (lowest factor):")
        for (league, year), f in rows[-3:][::-1]:
            info = stats[(league, year)]
            flag = "*" if info.get("is_fallback") else " "
            click.echo(f"    {flag} {league:<35s} {year}  factor={f:.4f}")
        click.echo("  Easiest (highest factor):")
        for (league, year), f in rows[:3]:
            info = stats[(league, year)]
            flag = "*" if info.get("is_fallback") else " "
            click.echo(f"    {flag} {league:<35s} {year}  factor={f:.4f}")

    saved = save_league_season_factors(result["cell_stats"], version=version)
    click.echo(f"\nSaved {saved} league-season factors (version={version}).")


@cli.command("show-league-factors")
@click.option("--stat-type", type=click.Choice(["batting", "pitching"]),
              default="batting")
@click.option("--version", default="v2")
@click.option("--year-min", type=int, default=2015)
def show_league_factors_cmd(stat_type: str, version: str, year_min: int):
    """Print a league × year factor heatmap."""
    from diamond_projections.db import Session
    from diamond_projections.models import LeagueSeasonFactor

    session = Session()
    try:
        rows = (
            session.query(LeagueSeasonFactor)
            .filter_by(stat_type=stat_type, version=version)
            .filter(LeagueSeasonFactor.year >= year_min)
            .all()
        )
    finally:
        session.close()

    if not rows:
        click.echo(f"No {stat_type} factors found for version={version}.")
        return

    df = pd.DataFrame([
        {"league": r.league, "year": r.year, "factor": r.factor,
         "level": r.level, "n_trans": r.n_transitions or 0,
         "fallback": r.is_fallback}
        for r in rows
    ])
    pivot = df.pivot_table(
        index="league", columns="year", values="factor", aggfunc="first",
    )
    level_rank = {"MLB": 0, "AAA": 1, "AA": 2, "A+": 3, "A": 4,
                  "Rookie": 5, "College": 6}
    league_level = df.groupby("league")["level"].first().to_dict()
    pivot = pivot.loc[sorted(
        pivot.index,
        key=lambda x: (level_rank.get(league_level.get(x), 99), x),
    )]

    click.echo(f"\n{stat_type.upper()} — factor by (league, year), version={version}:\n")
    header = f"  {'league':<32s} level"
    years = list(pivot.columns)
    for y in years:
        header += f"  {y:>6d}"
    click.echo(header)
    click.echo("-" * len(header))
    for league in pivot.index:
        row = f"  {league:<32s} {str(league_level.get(league, '?')):>5s}"
        for y in years:
            v = pivot.loc[league, y]
            row += "      --" if pd.isna(v) else f"  {v:6.3f}"
        click.echo(row)


# ===========================================================================
# Outcomes labeling
# ===========================================================================
@cli.command()
@click.option(
    "--through-year",
    type=int,
    default=None,
    help="Last MLB season to include. Defaults to the previous calendar year "
         "so an in-progress season can't corrupt thresholds.",
)
def label_outcomes(through_year):
    """Compute WAR proxies and label MLB outcomes (MLBer/Star)."""
    from diamond_projections.db import engine
    from diamond_projections.models import Base
    from diamond_projections.outcomes import label_outcomes as _label

    Base.metadata.create_all(engine)
    click.echo("Computing WAR proxies and labeling outcomes...")
    summary = _label(through_year=through_year)
    click.echo(f"(using MLB seasons through {summary['through_year']})")
    click.echo(f"Star threshold cohort: debut ≤ {summary['mature_debut_cutoff']}")
    click.echo(f"  Batter:  {summary['bat_star_threshold']:.3f} WAR/600PA "
               f"[{summary['bat_threshold_source']}]")
    click.echo(f"  Pitcher: {summary['pitch_star_threshold']:.3f} WAR/200IP "
               f"[{summary['pitch_threshold_source']}]")
    click.echo(f"\nBatters:  {summary['total_batters']:>6,} total | "
               f"{summary['mlber_batters']:>4,} MLBers | "
               f"{summary['star_batters']:>4,} Stars")
    click.echo(f"Pitchers: {summary['total_pitchers']:>6,} total | "
               f"{summary['mlber_pitchers']:>4,} MLBers | "
               f"{summary['star_pitchers']:>4,} Stars")


@cli.command("clear-cache")
def clear_cache():
    """Clear cached feature DataFrames."""
    from diamond_projections.features import clear_feature_cache
    clear_feature_cache()
    click.echo("Feature cache cleared.")


# ===========================================================================
# Comp model
# ===========================================================================
@cli.command("train-comp-models")
@click.option("--min-draft", type=int, default=2005,
              help="Oldest draft year to include in historical pool.")
@click.option("--max-draft", type=int, default=None,
              help="Newest draft year to include as comp (default: current year - 5).")
def train_comp_models_cmd(min_draft: int, max_draft: int | None):
    """Fit and save hitter + pitcher comp models."""
    from diamond_projections.features import build_hitter_features, build_pitcher_features
    from diamond_projections.model import (
        CompModel, build_historical_pool, save_comp_model,
    )

    click.echo("Building hitter features...")
    hf = build_hitter_features(use_cache=True)
    click.echo(f"  {len(hf)} rows, {hf['player_id'].nunique()} players")
    hpool = build_historical_pool(
        hf, min_draft_year=min_draft, max_draft_year=max_draft,
        player_type="hitter",
    )
    click.echo(f"  Historical pool: {len(hpool)} rows")
    hm = CompModel("hitter")
    hm.fit(hpool)
    save_comp_model(hm, "hitter")
    click.echo(f"  Saved hitter comp model — stages: {list(hm.pool_scaled.keys())}")

    click.echo("\nBuilding pitcher features...")
    pf = build_pitcher_features(use_cache=True)
    click.echo(f"  {len(pf)} rows, {pf['player_id'].nunique()} players")
    ppool = build_historical_pool(
        pf, min_draft_year=min_draft, max_draft_year=max_draft,
        player_type="pitcher",
    )
    click.echo(f"  Historical pool: {len(ppool)} rows")
    pm = CompModel("pitcher")
    pm.fit(ppool)
    save_comp_model(pm, "pitcher")
    click.echo(f"  Saved pitcher comp model — stages: {list(pm.pool_scaled.keys())}")


@cli.command()
@click.option("--player-type", type=click.Choice(["hitter", "pitcher", "both"]),
              default="both")
@click.option("--top-n", type=int, default=DEFAULT_TOP_N)
@click.option("--dev-stage", type=str, default=None)
@click.option("--n-comps", type=int, default=30)
@click.option("--output", type=click.Path(), default=None, help="Write results CSV")
def predict(player_type: str, top_n: int, dev_stage: str | None,
            n_comps: int, output: str | None):
    """Project current prospects using the comp engine.

    Uses the same calibrated pipeline (comp + GBM blend + Platt
    calibration + FV prior) as the deployed app, so the CSV output
    matches what's surfaced in Streamlit. Audit fix 2026-05-03 —
    pre-fix this command emitted raw uncalibrated comp output that
    disagreed with the app and the cards.
    """
    from diamond_projections.app_data import _calibrated_predict_prospects
    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.db import Session
    from diamond_projections.ensemble import load_gbm
    from diamond_projections.features import build_hitter_features, build_pitcher_features
    from diamond_projections.model import (
        CompModel, load_comp_model, headline,
    )
    from diamond_projections.models import Player

    types = ["hitter", "pitcher"] if player_type == "both" else [player_type]

    session = Session()
    try:
        names = {p.id: p.name_full for p in session.query(Player).all()}
    finally:
        session.close()

    all_rows = []
    for ptype in types:
        model = load_comp_model(ptype)
        if model is None:
            click.echo(f"No {ptype} comp model — run train-comp-models first.")
            continue
        click.echo(f"Projecting {ptype}s...")
        df = (build_hitter_features(use_cache=True) if ptype == "hitter"
              else build_pitcher_features(use_cache=True))
        if df.empty:
            continue
        df = df[~df["has_outcome"]]  # current prospects only
        latest = df.sort_values("dev_stage_rank", ascending=False) \
                   .groupby("player_id").first().reset_index()
        if dev_stage:
            latest = latest[latest["dev_stage"] == dev_stage]
        gbm = load_gbm(ptype)
        calibrator = load_calibrator(ptype)
        preds = _calibrated_predict_prospects(
            model, gbm, calibrator, latest, n_comps=n_comps,
        )
        preds["player_type"] = ptype
        preds["name"] = preds["player_id"].map(names)
        all_rows.append(preds)

    if not all_rows:
        click.echo("No predictions.")
        return

    combined = pd.concat(all_rows, ignore_index=True)
    combined = combined.sort_values("p_mlber", ascending=False)

    click.echo(f"\n--- Top {top_n} by P(MLBer) ---")
    for i, (_, row) in enumerate(combined.head(top_n).iterrows(), 1):
        tier_probs = {
            "Elite": row["p_elite"], "All-Star": row["p_allstar"],
            "Starter": row["p_starter"], "Platoon-Bench": row["p_platoon"],
            "Bust": row["p_bust"],
        }
        hl, _ = headline(tier_probs)
        click.echo(
            f"  {i:>3}. {row['name']:<28s} [{row['player_type'][0].upper()}] "
            f"{row['dev_stage']:<9s}  P(MLBer)={row['p_mlber']:.0%}  "
            f"P(Star)={row['p_star']:.0%}  → {hl}"
        )

    if output:
        combined.to_csv(output, index=False)
        click.echo(f"\nWrote results to {output}")


@cli.command("find-comps")
@click.argument("player_name")
@click.option("--player-type", type=click.Choice(["hitter", "pitcher"]),
              default="hitter")
@click.option("--n-comps", type=int, default=10)
def find_comps_cmd(player_name: str, player_type: str, n_comps: int):
    """Find historical comps for a prospect by name."""
    from diamond_projections.db import Session
    from diamond_projections.features import build_hitter_features, build_pitcher_features
    from diamond_projections.model import load_comp_model
    from diamond_projections.models import Player

    session = Session()
    try:
        matches = session.query(Player).filter(
            Player.name_full.ilike(f"%{player_name}%")
        ).all()
        names = {p.id: p.name_full for p in session.query(Player).all()}
    finally:
        session.close()

    if not matches:
        click.echo(f"No player matching '{player_name}'.")
        return
    if len(matches) > 1:
        click.echo(f"Multiple matches for '{player_name}':")
        for m in matches[:10]:
            click.echo(f"  - {m.name_full} (ID: {m.id})")
        return

    player = matches[0]
    model = load_comp_model(player_type)
    if model is None:
        click.echo(f"No {player_type} comp model — run train-comp-models first.")
        return

    df = (build_hitter_features(use_cache=True) if player_type == "hitter"
          else build_pitcher_features(use_cache=True))
    rows = df[df["player_id"] == player.id]
    if rows.empty:
        click.echo(f"No feature data for {player.name_full}.")
        return
    row = rows.sort_values("dev_stage_rank", ascending=False).iloc[0]
    click.echo(f"\n{player.name_full} ({row['dev_stage']} · {row['highest_level']})")
    proj = model.project(row, n_comps=n_comps)
    click.echo(f"  Projected WAR: career={proj['projected_career_war']:.1f}  "
               f"peak={proj['projected_peak_war']:.1f}")
    click.echo(f"  Tier probabilities:")
    for tier in ["Elite", "All-Star", "Starter", "Platoon-Bench", "Bust"]:
        click.echo(f"    {tier:<14s} {proj['tier_probs'][tier]:>6.1%}")
    click.echo(f"\n  Top {len(proj['comps'])} comps:")
    for _, c in proj["comps"].iterrows():
        nm = names.get(c["player_id"], f"id:{c['player_id']}")
        click.echo(
            f"    {nm:<25s} {c['tier']:<14s} "
            f"WAR={c['career_war']:>5.1f}  sim={c['similarity']:.3f}"
        )



# ===========================================================================
# Rankings board (CSV + PNG table)
# ===========================================================================
@cli.command("rankings")
@click.option("--top-n", type=int, default=100,
              help="Number of prospects to include.")
@click.option("--n-comps", type=int, default=30)
@click.option("--sort-by", type=click.Choice(
    ["upside", "career_war", "peak_war", "p_star", "p_mlber"]),
    default="upside",
    help="Ranking criterion. 'upside' is a blend of career + peak + P(Star).")
@click.option("--output-dir", type=click.Path(), default=None)
def rankings(top_n: int, n_comps: int, sort_by: str,
             output_dir: str | None):
    """Rank current prospects and write a CSV + PNG table."""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from diamond_projections.cards import (
        ACCENT_BAND, ACCENT_GREEN, ACCENT_GOLD, BG_COLOR, CARD_BG, CHIP_BG,
        DIVIDER, HIGHLIGHT, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
        TIER_COLORS,
    )
    from diamond_projections.config import DATA_DIR
    from diamond_projections.db import Session
    from diamond_projections.app_data import _calibrated_predict_prospects
    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.ensemble import load_gbm
    from diamond_projections.features import (
        build_hitter_features, build_pitcher_features,
    )
    from diamond_projections.model import (
        headline, load_comp_model,
    )
    from diamond_projections.models import Player

    out_dir = Path(output_dir) if output_dir else DATA_DIR / "rankings"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build feature sets and keep only current, active prospects
    hitters = build_hitter_features(use_cache=True)
    pitchers = build_pitcher_features(use_cache=True)

    cur_year = int(max(hitters["year"].max(), pitchers["year"].max()))
    prospect_cutoff = cur_year - 6

    def _latest(feat):
        if feat.empty:
            return feat
        idx = feat.groupby("player_id")["dev_stage_rank"].idxmax()
        return feat.loc[idx]

    # Include recent MLB debutants (they still have years of development
    # ahead). Filter only by how recently they entered pro ball.
    h_prospects = _latest(hitters)
    h_prospects = h_prospects[
        h_prospects["effective_draft_year"] >= prospect_cutoff
    ]
    p_prospects = _latest(pitchers)
    p_prospects = p_prospects[
        p_prospects["effective_draft_year"] >= prospect_cutoff
    ]

    h_model = load_comp_model("hitter")
    p_model = load_comp_model("pitcher")
    if h_model is None or p_model is None:
        click.echo("Comp models missing — run train-comp-models first.")
        return

    # Calibrated pipeline (audit fix 2026-05-03): apply GBM blend +
    # Platt calibration + FV prior so on-disk CSV/PNG outputs match
    # what the deployed Streamlit app shows.
    h_gbm = load_gbm("hitter")
    p_gbm = load_gbm("pitcher")
    h_cal = load_calibrator("hitter")
    p_cal = load_calibrator("pitcher")

    rows = []
    if not h_prospects.empty:
        h_pred = _calibrated_predict_prospects(
            h_model, h_gbm, h_cal, h_prospects, n_comps=n_comps,
        )
        h_pred["player_type"] = "hitter"
        rows.append(h_pred)
    if not p_prospects.empty:
        p_pred = _calibrated_predict_prospects(
            p_model, p_gbm, p_cal, p_prospects, n_comps=n_comps,
        )
        p_pred["player_type"] = "pitcher"
        rows.append(p_pred)
    if not rows:
        click.echo("No prospects to rank.")
        return
    df = pd.concat(rows, ignore_index=True)

    # Upside composite — weighted blend emphasizing peak + star probability
    df["upside"] = (
        df["projected_career_war"] * 0.5
        + df["projected_peak_war"] * 2.0
        + df["p_star"] * 10.0
    )

    # Resolve names + org
    sess = Session()
    id_to_name = {p.id: p.name_full for p in sess.query(Player).all()}
    sess.close()
    df["name"] = df["player_id"].map(id_to_name)

    # Headline + tier for each row
    def _hl(r):
        tp = {"Elite": r["p_elite"], "All-Star": r["p_allstar"],
              "Starter": r["p_starter"], "Platoon-Bench": r["p_platoon"],
              "Bust": r["p_bust"]}
        h, tier = headline(tp)
        return pd.Series({"headline": h, "headline_tier": tier})
    df[["headline", "headline_tier"]] = df.apply(_hl, axis=1)

    # Rank + slice
    ascending = False
    df = df.sort_values(sort_by, ascending=ascending).head(top_n).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    # Write CSV
    csv_cols = [
        "rank", "name", "player_type", "dev_stage", "year",
        "headline", "headline_tier",
        "p_mlber", "p_star",
        "p_elite", "p_allstar", "p_starter", "p_platoon", "p_bust",
        "projected_career_war",
        "career_war_p10", "career_war_p50", "career_war_p90",
        "projected_peak_war",
        "peak_war_p10", "peak_war_p50", "peak_war_p90",
        "upside",
        "milbe_woba", "milbe_fip", "k_pct", "bb_pct",
        "age_vs_level", "highest_level",
        "player_id",
    ]
    csv_cols = [c for c in csv_cols if c in df.columns]
    csv_path = out_dir / f"top_{top_n}_by_{sort_by}.csv"
    df[csv_cols].to_csv(csv_path, index=False)
    click.echo(f"Wrote CSV: {csv_path}")

    # Render PNG table
    # Show top N rows in a clean matplotlib table
    png_path = out_dir / f"top_{top_n}_by_{sort_by}.png"
    shown = df.head(min(top_n, 40))  # table stays readable at ~40 rows
    n_rows = len(shown)

    fig_w, row_h = 14.0, 0.30
    fig_h = max(2.0, 1.5 + n_rows * row_h)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=130)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Title
    ax.text(0.5, 0.975,
            f"Diamond Projections — Top {n_rows} Prospects by {sort_by}",
            ha="center", va="top", fontsize=18,
            color=HIGHLIGHT, fontweight="bold")
    ax.text(0.5, 0.945,
            f"updated {pd.Timestamp.now().date().isoformat()}  ·  "
            f"{cur_year} season snapshot",
            ha="center", va="top",
            fontsize=10, color=TEXT_MUTED, style="italic")

    # Column positions and headers
    cols = [
        ("#",       0.025, "left"),
        ("Player",  0.050, "left"),
        ("Type",    0.245, "left"),
        ("Stage",   0.285, "left"),
        ("Headline",0.345, "left"),
        ("P(Elite)", 0.560, "right"),
        ("P(Star)",  0.625, "right"),
        ("P(MLBer)", 0.695, "right"),
        ("Career WAR", 0.790, "right"),
        ("Peak WAR", 0.875, "right"),
        ("Upside",   0.970, "right"),
    ]
    header_y = 0.900
    for label, x, align in cols:
        ax.text(x, header_y, label,
                ha=align, va="center",
                fontsize=9, color=TEXT_SECONDARY, fontweight="bold")
    # Divider under header
    ax.plot([0.02, 0.98], [header_y - 0.018, header_y - 0.018],
            color=DIVIDER, linewidth=0.7, alpha=0.7)

    # Rows
    top_y = header_y - 0.030
    for i, r in shown.iterrows():
        y = top_y - i * (0.890 / max(n_rows, 1))
        # Subtle zebra shading
        if i % 2 == 0:
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle(
                (0.018, y - 0.012), 0.964, 0.025,
                facecolor=CARD_BG, edgecolor="none", alpha=0.45,
            ))
        tier_color = TIER_COLORS.get(r["headline_tier"], TEXT_PRIMARY)
        row_vals = [
            (f"{int(r['rank'])}", "left", TEXT_MUTED, 9, "normal"),
            (str(r.get("name", ""))[:26], "left", TEXT_PRIMARY, 9.5, "bold"),
            (r["player_type"][0].upper(), "left", TEXT_SECONDARY, 9, "normal"),
            (str(r["dev_stage"]), "left", TEXT_SECONDARY, 9, "normal"),
            (str(r["headline"])[:24], "left", tier_color, 9, "bold"),
            (f"{r['p_elite']:.0%}", "right", TIER_COLORS['Elite'], 9, "bold"),
            (f"{r['p_star']:.0%}", "right", TIER_COLORS['All-Star'], 9, "bold"),
            (f"{r['p_mlber']:.0%}", "right", ACCENT_GREEN, 9, "bold"),
            (f"{r['projected_career_war']:.1f}", "right", TEXT_PRIMARY, 9, "bold"),
            (f"{r['projected_peak_war']:.1f}", "right", TEXT_PRIMARY, 9, "normal"),
            (f"{r['upside']:.1f}", "right", ACCENT_GOLD, 9, "bold"),
        ]
        for (label, _x, align), (val, _a, color, fs, fw) in zip(cols, row_vals):
            ax.text(_x, y, val, ha=align, va="center",
                    fontsize=fs, color=color, fontweight=fw)

    # Footer
    ax.text(0.5, 0.02, "Diamond Projections",
            ha="center", va="bottom",
            fontsize=11, color=HIGHLIGHT, fontweight="bold")

    fig.savefig(png_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    click.echo(f"Wrote PNG:  {png_path}")


# ===========================================================================
# Org farm system strength
# ===========================================================================
@cli.command("org-strength")
@click.option("--top-per-org", type=int, default=10,
              help="How many top prospects per org to aggregate.")
@click.option("--n-comps", type=int, default=30)
@click.option("--output-dir", type=click.Path(), default=None)
def org_strength(top_per_org: int, n_comps: int, output_dir: str | None):
    """Aggregate per-org prospect capital into a ranked table.

    For each organization, sum the upside score of its top-N prospects.
    Writes both a CSV and a PNG table.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt

    from diamond_projections.cards import (
        BG_COLOR, CARD_BG, DIVIDER, HIGHLIGHT,
        TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
        ACCENT_GREEN, ACCENT_GOLD,
    )
    from diamond_projections.config import DATA_DIR
    from diamond_projections.db import Session
    from diamond_projections.features import (
        build_hitter_features, build_pitcher_features,
    )
    from diamond_projections.app_data import _calibrated_predict_prospects
    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.ensemble import load_gbm
    from diamond_projections.model import load_comp_model
    from diamond_projections.models import Player, Season
    from sqlalchemy import func, select

    out_dir = Path(output_dir) if output_dir else DATA_DIR / "rankings"
    out_dir.mkdir(parents=True, exist_ok=True)

    hitters = build_hitter_features(use_cache=True)
    pitchers = build_pitcher_features(use_cache=True)
    cur_year = int(max(hitters["year"].max(), pitchers["year"].max()))
    prospect_cutoff = cur_year - 6

    def _latest(feat):
        if feat.empty:
            return feat
        idx = feat.groupby("player_id")["dev_stage_rank"].idxmax()
        return feat.loc[idx]

    # Include recent MLB debutants (they still have years of development
    # ahead). Filter only by how recently they entered pro ball.
    h_prospects = _latest(hitters)
    h_prospects = h_prospects[
        h_prospects["effective_draft_year"] >= prospect_cutoff
    ]
    p_prospects = _latest(pitchers)
    p_prospects = p_prospects[
        p_prospects["effective_draft_year"] >= prospect_cutoff
    ]

    h_model = load_comp_model("hitter")
    p_model = load_comp_model("pitcher")
    # Calibrated pipeline (audit fix 2026-05-03) — see ``rankings``.
    h_gbm = load_gbm("hitter") if h_model is not None else None
    p_gbm = load_gbm("pitcher") if p_model is not None else None
    h_cal = load_calibrator("hitter") if h_model is not None else None
    p_cal = load_calibrator("pitcher") if p_model is not None else None
    rows = []
    if not h_prospects.empty and h_model is not None:
        hp = _calibrated_predict_prospects(
            h_model, h_gbm, h_cal, h_prospects, n_comps=n_comps,
        )
        hp["player_type"] = "hitter"
        rows.append(hp)
    if not p_prospects.empty and p_model is not None:
        pp = _calibrated_predict_prospects(
            p_model, p_gbm, p_cal, p_prospects, n_comps=n_comps,
        )
        pp["player_type"] = "pitcher"
        rows.append(pp)
    if not rows:
        click.echo("No prospects to rank.")
        return
    df = pd.concat(rows, ignore_index=True)

    df["upside"] = (
        df["projected_career_war"] * 0.5
        + df["projected_peak_war"] * 2.0
        + df["p_star"] * 10.0
    )

    # Org lookup: most-recent org per player
    sess = Session()
    latest_year_per_player = (
        select(Season.player_id, func.max(Season.year).label("max_year"))
        .group_by(Season.player_id)
        .subquery()
    )
    org_rows = sess.execute(
        select(Season.player_id, Season.org, Season.team)
        .join(
            latest_year_per_player,
            (Season.player_id == latest_year_per_player.c.player_id)
            & (Season.year == latest_year_per_player.c.max_year),
        )
    ).all()
    pid_to_org = {}
    for pid, org, team in org_rows:
        pid_to_org.setdefault(pid, org or team or "Unknown")
    sess.close()
    df["org"] = df["player_id"].map(pid_to_org).fillna("Unknown")

    # Whitelist to the 30 MLB organizations (org data is unnormalized and
    # includes MiLB-affiliate and amateur-team names that would clutter the
    # ranking). Minor-league affiliates map to their parent club here.
    MLB_ORG_NAMES = {
        "Arizona Diamondbacks", "Atlanta Braves", "Baltimore Orioles",
        "Boston Red Sox", "Chicago Cubs", "Chicago White Sox",
        "Cincinnati Reds", "Cleveland Guardians", "Colorado Rockies",
        "Detroit Tigers", "Houston Astros", "Kansas City Royals",
        "Los Angeles Angels", "Los Angeles Dodgers", "Miami Marlins",
        "Milwaukee Brewers", "Minnesota Twins", "New York Mets",
        "New York Yankees", "Athletics", "Oakland Athletics",
        "Philadelphia Phillies", "Pittsburgh Pirates", "San Diego Padres",
        "San Francisco Giants", "Seattle Mariners", "St. Louis Cardinals",
        "Tampa Bay Rays", "Texas Rangers", "Toronto Blue Jays",
        "Washington Nationals",
    }

    # Aggregate: top-N upside per org
    org_rows = []
    for org, g in df.groupby("org"):
        if org not in MLB_ORG_NAMES:
            continue
        top = g.sort_values("upside", ascending=False).head(top_per_org)
        org_rows.append({
            "org": org,
            "prospect_capital": float(top["upside"].sum()),
            "sum_career_war": float(top["projected_career_war"].sum()),
            "n_star_candidates": int((top["p_star"] >= 0.25).sum()),
            "n_probable_mlbers": int((top["p_mlber"] >= 0.50).sum()),
            "n_prospects_considered": int(len(top)),
        })
    org_df = pd.DataFrame(org_rows).sort_values(
        "prospect_capital", ascending=False
    ).reset_index(drop=True)
    org_df.insert(0, "rank", org_df.index + 1)

    csv_path = out_dir / f"org_strength_top{top_per_org}.csv"
    org_df.to_csv(csv_path, index=False)
    click.echo(f"Wrote CSV: {csv_path}")

    # Render PNG
    png_path = out_dir / f"org_strength_top{top_per_org}.png"
    n_rows = len(org_df)
    fig_w, row_h = 10.0, 0.28
    fig_h = max(2.0, 1.5 + n_rows * row_h)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=130)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    ax.text(0.5, 0.97,
            f"Farm System Strength — sum of top-{top_per_org} prospect upside",
            ha="center", va="top", fontsize=16,
            color=HIGHLIGHT, fontweight="bold")
    ax.text(0.5, 0.938,
            f"updated {pd.Timestamp.now().date().isoformat()}",
            ha="center", va="top",
            fontsize=9, color=TEXT_MUTED, style="italic")

    cols = [
        ("#", 0.03, "left"),
        ("Organization", 0.06, "left"),
        ("Prospect Capital", 0.55, "right"),
        (f"Σ Career WAR (top {top_per_org})", 0.72, "right"),
        ("# Probable MLBers", 0.87, "right"),
        ("# Star Candidates", 0.97, "right"),
    ]
    header_y = 0.895
    for label, x, align in cols:
        ax.text(x, header_y, label,
                ha=align, va="center",
                fontsize=9, color=TEXT_SECONDARY, fontweight="bold")
    ax.plot([0.02, 0.98], [header_y - 0.018, header_y - 0.018],
            color=DIVIDER, linewidth=0.7, alpha=0.7)

    top_y = header_y - 0.030
    from matplotlib.patches import Rectangle
    for i, r in org_df.iterrows():
        y = top_y - i * (0.870 / max(n_rows, 1))
        if i % 2 == 0:
            ax.add_patch(Rectangle(
                (0.018, y - 0.012), 0.964, 0.025,
                facecolor=CARD_BG, edgecolor="none", alpha=0.45,
            ))
        row_vals = [
            (f"{int(r['rank'])}", "left", TEXT_MUTED, 9, "normal"),
            (str(r["org"])[:30], "left", TEXT_PRIMARY, 9.5, "bold"),
            (f"{r['prospect_capital']:.1f}", "right", ACCENT_GOLD, 9, "bold"),
            (f"{r['sum_career_war']:.1f}", "right", TEXT_PRIMARY, 9, "normal"),
            (f"{int(r['n_probable_mlbers'])}", "right", ACCENT_GREEN, 9, "bold"),
            (f"{int(r['n_star_candidates'])}", "right", ACCENT_GOLD, 9, "bold"),
        ]
        for (label, _x, align), (val, _a, color, fs, fw) in zip(cols, row_vals):
            ax.text(_x, y, val, ha=align, va="center",
                    fontsize=fs, color=color, fontweight=fw)

    ax.text(0.5, 0.02, "Diamond Projections",
            ha="center", va="bottom",
            fontsize=10, color=HIGHLIGHT, fontweight="bold")

    fig.savefig(png_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    click.echo(f"Wrote PNG:  {png_path}")


# ===========================================================================
# Compare two prospects
# ===========================================================================
@cli.command("compare")
@click.argument("player_a")
@click.argument("player_b")
@click.option("--n-comps", type=int, default=30)
def compare(player_a: str, player_b: str, n_comps: int):
    """Side-by-side comparison of two prospects (text output)."""
    from diamond_projections.db import Session
    from diamond_projections.features import (
        build_hitter_features, build_pitcher_features,
    )
    from diamond_projections.model import (
        headline, load_comp_model,
    )
    from diamond_projections.models import Player

    hitters = build_hitter_features(use_cache=True)
    pitchers = build_pitcher_features(use_cache=True)
    h_model = load_comp_model("hitter")
    p_model = load_comp_model("pitcher")

    sess = Session()
    all_players = sess.query(Player).all()
    sess.close()

    def _resolve(q: str):
        # Accept either a name substring or a numeric id
        if q.isdigit():
            pid = int(q)
            p = next((pp for pp in all_players if pp.id == pid), None)
            return p
        ql = q.lower().strip()
        exact = [p for p in all_players if p.name_full.lower() == ql]
        if len(exact) == 1:
            return exact[0]
        matches = [p for p in all_players if ql in p.name_full.lower()]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            click.echo(f"No player matching '{q}'.")
            return None
        click.echo(f"Multiple matches for '{q}':")
        for m in matches[:5]:
            click.echo(f"  - {m.name_full} (id {m.id})")
        click.echo("Pass an exact name or player ID.")
        return None

    pa = _resolve(player_a)
    pb = _resolve(player_b)
    if pa is None or pb is None:
        return

    def _find_prospect_row(p):
        """Return (feat_row, ptype)."""
        for feat, model, ptype in [
            (hitters, h_model, "hitter"),
            (pitchers, p_model, "pitcher"),
        ]:
            rows = feat[feat["player_id"] == p.id]
            if rows.empty:
                continue
            row = rows.sort_values("dev_stage_rank", ascending=False).iloc[0]
            return row, model, ptype
        return None, None, None

    row_a, m_a, t_a = _find_prospect_row(pa)
    row_b, m_b, t_b = _find_prospect_row(pb)
    if row_a is None or row_b is None:
        click.echo("Could not find feature rows for one of the players.")
        return

    proj_a = m_a.project(row_a, n_comps=n_comps)
    proj_b = m_b.project(row_b, n_comps=n_comps)
    hl_a, _ = headline(proj_a["tier_probs"])
    hl_b, _ = headline(proj_b["tier_probs"])

    # Format side-by-side
    def _fmt(r, p, hl, t):
        milbe = r["milbe_woba"] if t == "hitter" else r["milbe_fip"]
        milbe_label = "MiLBe wOBA" if t == "hitter" else "MiLBe FIP"
        fmt = ".3f" if t == "hitter" else ".2f"
        return [
            ("Type", t),
            ("Dev stage", r["dev_stage"]),
            ("Headline", hl),
            ("P(MLBer)", f"{p['p_mlber']:.0%}"),
            ("P(Star)",  f"{p['p_star']:.0%}"),
            ("P(Elite)", f"{p['tier_probs']['Elite']:.0%}"),
            ("P(All-Star)", f"{p['tier_probs']['All-Star']:.0%}"),
            ("P(Starter)",  f"{p['tier_probs']['Starter']:.0%}"),
            ("P(Platoon)",  f"{p['tier_probs']['Platoon-Bench']:.0%}"),
            ("P(Bust)",     f"{p['tier_probs']['Bust']:.0%}"),
            ("Career WAR",  f"{p['projected_career_war']:.1f}"),
            ("Peak WAR",    f"{p['projected_peak_war']:.1f}"),
            (milbe_label,   f"{milbe:{fmt}}"),
            ("K%",          f"{(r.get('k_pct') or 0) * 100:.1f}"),
            ("BB%",         f"{(r.get('bb_pct') or 0) * 100:.1f}"),
            ("Age vs level", f"{r.get('age_vs_level', 0):.1f}y"),
            ("Highest level", str(r.get("highest_level") or "")),
        ]

    lines_a = _fmt(row_a, proj_a, hl_a, t_a)
    lines_b = _fmt(row_b, proj_b, hl_b, t_b)

    click.echo()
    click.echo(f"  {'':<20} {pa.name_full:>28}  |  {pb.name_full:<28}")
    click.echo(f"  {'':<20} {'-' * 28}  +  {'-' * 28}")
    for (k, va), (_, vb) in zip(lines_a, lines_b):
        click.echo(f"  {k:<20} {str(va):>28}  |  {str(vb):<28}")

    # Top comps summary + why-they-matched
    click.echo()
    click.echo("  Top comps:")
    name_lookup = {p.id: p.name_full for p in all_players}
    for label, proj, model_used, row_used in [
        (pa.name_full, proj_a, m_a, row_a),
        (pb.name_full, proj_b, m_b, row_b),
    ]:
        click.echo(f"    {label}:")
        comps = proj["comps"]
        if comps is None or comps.empty:
            click.echo("      (none)")
            continue
        for _, c in comps.head(3).iterrows():
            cpid = int(c["player_id"])
            nm = name_lookup.get(cpid, f"id:{cpid}")
            click.echo(
                f"      · {nm:<24} sim={c.get('similarity', 0):.0%}  "
                f"tier={c.get('tier', '?'):<13} WAR={c.get('career_war', 0):.1f}"
            )
            # Top 3 driver features (most differentiating — "here's
            # where the prospect diverges from this comp").
            drivers = model_used.explain_similarity(row_used, cpid, top_k=3)
            if drivers:
                fmt_drivers = ", ".join(
                    f"{name}: {d:.2f}" for name, d in drivers
                )
                click.echo(f"        differs most on: {fmt_drivers}")


# ===========================================================================
# Validation
# ===========================================================================
@cli.command("ingest-injuries-mlb")
@click.option("--start", type=int, default=2010,
              help="First year to fetch (default 2010).")
@click.option("--end", type=int, default=None,
              help="Last year to fetch, inclusive (default: current year).")
def ingest_injuries_mlb(start: int, end: int | None):
    """Backfill IL placements from the MLB StatsAPI transactions feed.

    Pulls every "Status Change" transaction whose description contains
    "injured list" / "disabled list" and persists it to
    player_injuries. Idempotent on the StatsAPI tx id, so re-runs are
    no-ops. Covers MLB and MiLB IL events from 2010 forward.
    """
    from diamond_projections.injury_ingest import ingest_injuries as _ingest
    counts = _ingest(start_year=start, end_year=end)
    click.echo(f"Fetched: {counts['fetched']}")
    click.echo(f"  Inserted: {counts['inserted']}")
    click.echo(f"  Skipped (already ingested): "
               f"{counts['skipped_duplicate']}")
    click.echo(f"  Skipped (no player match): "
               f"{counts['skipped_no_player']}")


@cli.command("ingest-contracts")
@click.option("--team", "teams", multiple=True,
              help="FG team slug (e.g. yankees). Repeatable; default all 30.")
@click.option("--from-dir", type=click.Path(exists=True, file_okay=False),
              default=None,
              help="Parse saved <team-slug>.html payroll pages from this "
                   "directory instead of fetching live.")
@click.option("--rate-limit", type=float, default=5.0,
              help="Seconds between live team-page requests.")
def ingest_contracts_cmd(teams: tuple[str, ...], from_dir: str | None,
                         rate_limit: float):
    """Snapshot MLB contracts from FanGraphs RosterResource payroll pages.

    Replaces each fetched player's rows in ``contracts``. FanGraphs
    sits behind Cloudflare: when it serves a bot challenge, the
    command stops fetching and lists the blocked teams (it does not
    try to bypass the challenge). Use --from-dir with browser-saved
    pages in that case.
    """
    from diamond_projections.contract_ingest import TEAM_SLUGS, ingest_contracts
    from diamond_projections.db import engine
    from diamond_projections.models import Base
    Base.metadata.create_all(engine)
    counts = ingest_contracts(tuple(teams) or TEAM_SLUGS, from_dir=from_dir,
                              rate_limit_s=rate_limit)
    click.echo(f"Teams ingested: {len(counts['teams_ok'])}")
    if counts["teams_blocked"]:
        click.echo(f"  Blocked by bot challenge: {', '.join(counts['teams_blocked'])}")
    if counts["teams_failed"]:
        click.echo(f"  Failed / missing: {', '.join(counts['teams_failed'])}")
    click.echo(f"Players: {counts['players']} "
               f"(matched to players.mlb_id: {counts['matched_players']})")
    click.echo(f"Contract-season rows written: {counts['rows']}")
    if counts["skipped"]:
        click.echo(f"  Skipped: {dict(counts['skipped'])}")
    if not counts["teams_ok"]:
        raise SystemExit(1)


@cli.command("ingest-mlb-seasons")
@click.option("--start", type=int, default=1985,
              help="First season (default 1985 — pre-1995 rows are only "
                   "used to detect pre-1995 debuts).")
@click.option("--end", type=int, default=DEFAULT_SEASON_END,
              help="Last season, inclusive.")
@click.option("--kinds", default="bat,pit,oaa",
              help="Comma list of bat / pit / oaa.")
@click.option("--sleep", type=float, default=3.0,
              help="Seconds between requests.")
def ingest_mlb_seasons_cmd(start: int, end: int, kinds: str, sleep: float):
    """FanGraphs per-season fWAR lines + Savant OAA for the MLB comp model."""
    from diamond_projections.mlb_ingest import ingest_mlb_seasons
    counts = ingest_mlb_seasons(start, end, kinds=tuple(kinds.split(",")),
                                sleep=sleep)
    for (year, kind), n in sorted(counts.items()):
        click.echo(f"{year} {kind}: {n}")


@cli.command("validate-mlb")
@click.option("--as-of", "as_of", default="2012,2016,2019,2022",
              help="Comma list of as-of years.")
@click.option("--output", type=click.Path(), default=None,
              help="Report path (default data/validation/mlb_walk_forward.md).")
def validate_mlb_cmd(as_of: str, output: str | None):
    """Walk-forward validation of the MLB comp model vs a Marcel-WAR baseline."""
    from pathlib import Path

    from diamond_projections.validate_mlb import DEFAULT_REPORT, run_walk_forward
    years = tuple(int(y) for y in as_of.split(","))
    out = Path(output) if output else DEFAULT_REPORT
    run_walk_forward(years, out_path=out)
    click.echo(f"Wrote {out}")


@cli.command("validate-trajectory")
@click.option("--cache-dir", type=click.Path(file_okay=False), default=None,
              help="Reuse/persist per-cohort eval pickles here (re-runs skip the "
                   "expensive frozen-feature builds).")
def validate_trajectory_cmd(cache_dir: str | None):
    """Walk-forward scale check + gray-zone ramp sweep for the trajectory layer.

    Writes data/validation/trajectory_walk_forward.md, the correction
    factors, ramp and Methodology validation entries
    (trajectory_corrections.json) that build-snapshot loads.
    """
    from pathlib import Path

    from diamond_projections.validate_trajectory import CORRECTIONS_PATH, REPORT_PATH, run
    cd = Path(cache_dir) if cache_dir else None
    if cd:
        cd.mkdir(parents=True, exist_ok=True)
    run(cache_dir=cd)
    click.echo(f"Wrote {REPORT_PATH} and {CORRECTIONS_PATH}")


@cli.command("build-snapshot")
@click.option("--as-of", "as_of", default=None, help="as_of_date (YYYY-MM-DD; default today).")
@click.option("--draws", type=int, default=1000, help="Joint trajectory draws per player.")
@click.option("--limit", type=int, default=None,
              help="Debug: project only a random N players per type.")
@click.option("--keep", type=int, default=2,
              help="Snapshots to retain (0 = all). Deltas need only the previous one; "
                   "each snapshot is ~55 MB in the DB.")
def build_snapshot_cmd(as_of: str | None, draws: int, limit: int | None, keep: int):
    """Project every current player and write one current API snapshot."""
    from datetime import date

    from diamond_projections.snapshot import build_snapshot
    d = date.fromisoformat(as_of) if as_of else None
    res = build_snapshot(as_of=d, n_draws=draws, limit=limit, keep_snapshots=keep)
    pop = res["meta"]["population"]
    click.echo(f"Snapshot {res['snapshot_id']}: {res['n']} players "
               f"(prospect {pop['prospect']}, mlb {pop['mlb']}, vet {pop['vet']}); "
               f"timing {res['timing_s']}")
    click.echo(f"Exclusions: {res['meta']['population_exclusions']}")


@cli.command("ingest-statcast")
@click.option("--start", type=int, default=2016, help="First season.")
@click.option("--end", type=int, default=None, help="Last season (inclusive).")
@click.option("--kind", type=click.Choice(["batting", "pitching", "both"]),
              default="both")
@click.option("--refresh", is_flag=True,
              help="Re-download cached Savant CSVs (use for an in-progress or just-finished season).")
def ingest_statcast(start: int, end: int | None, kind: str, refresh: bool):
    """Pull Statcast leaderboards (batting and/or pitching) from Savant."""
    from datetime import date
    from diamond_projections.db import engine
    from diamond_projections.models import Base
    from diamond_projections.statcast_loader import (
        fetch_savant_batting_leaderboard,
        fetch_savant_pitching_leaderboard,
    )

    # Ensure Statcast tables exist (they were added to the schema later).
    Base.metadata.create_all(engine)

    if end is None:
        end = date.today().year
    total = 0
    for yr in range(start, end + 1):
        if kind in ("batting", "both"):
            click.echo(f"Savant batting {yr}...")
            n = fetch_savant_batting_leaderboard(yr, refresh=refresh)
            click.echo(f"  Ingested {n} batter rows.")
            total += n
        if kind in ("pitching", "both"):
            click.echo(f"Savant pitching {yr}...")
            n = fetch_savant_pitching_leaderboard(yr, refresh=refresh)
            click.echo(f"  Ingested {n} pitcher rows.")
            total += n
    click.echo(f"Total ingested: {total}")


@cli.command("backfill-bonuses")
@click.option("--years", type=str, default="2005-2014",
              help="Year range, e.g. '2005-2014' or '2010-2012' or '2014'.")
@click.option("--max-round", type=int, default=15,
              help="Skip rounds past this. Default 15 (≥90% of bonus signal).")
@click.option("--rate-limit-s", type=float, default=4.0,
              help="Seconds between requests to baseball-reference.com. "
                   "BR rate-limits at ~20 req/min; 4s = ~11 req/min, safe.")
def backfill_bonuses_cmd(years: str, max_round: int, rate_limit_s: float):
    """Scrape historical signing bonuses from Baseball Reference and
    populate Player.signing_bonus where currently NULL or 0. Idempotent."""
    from diamond_projections.bonus_backfill import backfill, coverage_summary

    if "-" in years:
        lo, hi = years.split("-", 1)
        year_range = range(int(lo), int(hi) + 1)
    else:
        year_range = [int(years)]

    click.echo(f"Backfill scope: years={list(year_range)} rounds=1..{max_round}")
    click.echo("Coverage BEFORE:")
    for y, total, with_bonus in coverage_summary(year_range):
        pct = with_bonus / total if total else 0
        click.echo(f"  {y}: {with_bonus:>4} / {total:>4} ({pct:.1%})")

    report = backfill(years=year_range, max_round=max_round,
                      rate_limit_s=rate_limit_s)

    click.echo()
    click.echo("Coverage AFTER:")
    for y, total, with_bonus in coverage_summary(year_range):
        pct = with_bonus / total if total else 0
        click.echo(f"  {y}: {with_bonus:>4} / {total:>4} ({pct:.1%})")

    click.echo()
    click.echo(f"Fetched picks: {report.fetched_picks}")
    click.echo(f"Matched to Player rows: {report.matched_picks}")
    click.echo(f"Updated Player.signing_bonus: {report.updated_rows}")
    click.echo(f"Skipped (already set, non-zero): {report.skipped_already_set}")
    click.echo(f"Skipped (no Player match): {len(report.skipped_unmatched)}")
    click.echo(f"Skipped (ambiguous match): {len(report.skipped_ambiguous)}")
    if report.skipped_ambiguous:
        click.echo("  Ambiguous picks (review manually):")
        for y, rd, pk, name in report.skipped_ambiguous[:20]:
            click.echo(f"    {y} r{rd} p{pk}: {name}")


@cli.command("backfill-fv")
@click.option("--years", type=str, default="2017-2018",
              help="Year range, e.g. '2017-2018' or single '2018'. "
                   "FG archive only serves 2017+ on this URL pattern.")
@click.option("--rate-limit-s", type=float, default=2.5,
              help="Seconds between FG board fetches (>=2.0 enforced "
                   "by spec).")
@click.option("--in-season", is_flag=True,
              help="Fetch the in-season (mid-year) update instead of "
                   "the preseason board.")
def backfill_fv_cmd(years: str, rate_limit_s: float, in_season: bool):
    """Scrape archived FanGraphs prospect boards and populate
    ScoutingGrades for HISTORICAL prospects (graduated / washed-out
    cohorts) without an existing row. Idempotent — never mutates
    existing rows."""
    from diamond_projections.fv_backfill import backfill

    if "-" in years:
        lo, hi = years.split("-", 1)
        year_range = list(range(int(lo), int(hi) + 1))
    else:
        year_range = [int(years)]

    if rate_limit_s < 2.0:
        click.echo(f"rate-limit-s={rate_limit_s} < 2s; bumping to 2.0")
        rate_limit_s = 2.0

    click.echo(f"FV backfill scope: years={year_range} "
               f"in_season={in_season} rate_limit_s={rate_limit_s}")

    report = backfill(
        years=year_range, rate_limit_s=rate_limit_s, in_season=in_season,
    )

    click.echo()
    click.echo(f"Total fetched prospects: {report.fetched_prospects}")
    click.echo(f"Matched to Player rows:  {report.matched_players}")
    click.echo(f"INSERTED scouting_grades rows: {report.inserted_rows}")
    click.echo(f"Skipped (player already had row): {report.skipped_already_present}")
    click.echo(f"Skipped (no Player match): {len(report.skipped_unmatched)}")
    click.echo(f"Skipped (ambiguous): {len(report.skipped_ambiguous)}")
    click.echo()
    click.echo("Per-year breakdown:")
    for y, stats in sorted(report.by_year.items()):
        click.echo(f"  {y}: fetched={stats['fetched']:>4} "
                   f"matched={stats['matched']:>4} "
                   f"inserted={stats['inserted']:>4} "
                   f"already_present={stats['already_present']:>4}")


@cli.command("ingest-amateur-class")
@click.option("--year", type=int, default=2026,
              help="Draft year — fetches the FG <year>-mlb-draft board.")
@click.option("--rate-limit-s", type=float, default=2.5,
              help="Seconds between FG fetches (>=2.0 enforced).")
def ingest_amateur_class_cmd(year: int, rate_limit_s: float):
    """Scrape the FanGraphs amateur-draft board and populate Player +
    ScoutingGrades for the upcoming draft class. Foundation for the
    predraft.py mock-draft tool."""
    from diamond_projections.amateur_ingest import ingest_amateur_class

    if rate_limit_s < 2.0:
        click.echo(f"rate-limit-s={rate_limit_s} < 2s; bumping to 2.0")
        rate_limit_s = 2.0

    click.echo(f"Ingesting FG {year}-mlb-draft board "
               f"(rate_limit_s={rate_limit_s})")
    report = ingest_amateur_class(year=year, rate_limit_s=rate_limit_s)

    click.echo()
    click.echo(f"Fetched prospects: {report.fetched_prospects}")
    click.echo(f"  Players created: {report.players_created}")
    click.echo(f"  Players updated: {report.players_updated}")
    click.echo(f"  Players matched existing (real MLB ID): "
               f"{report.players_matched_existing}")
    click.echo(f"  ScoutingGrades created: {report.grades_created}")
    click.echo(f"  ScoutingGrades updated: {report.grades_updated}")
    if report.skipped_no_id or report.skipped_no_name:
        click.echo(f"  Skipped: no_id={report.skipped_no_id} "
                   f"no_name={report.skipped_no_name}")
    click.echo()
    click.echo("Top 10 by FV:")
    for rank, fv, name, pos in report.top_by_fv:
        click.echo(f"  #{rank:>3} FV={fv}  {name:30s}  {pos}")
    click.echo()
    click.echo(f"Position dist: {report.position_dist}")
    click.echo(f"School type dist: {report.school_type_dist}")
    click.echo(f"Country dist: {report.country_dist}")
    click.echo(f"Missing DOB: {report.no_dob_count}, "
               f"missing Height: {report.no_height_count}")


@cli.command("ingest-pipeline-class")
@click.option("--year", type=int, default=2026,
              help="Draft year — fetches sel-pr-<year>-draft from MLB.com.")
@click.option("--rate-limit-s", type=float, default=2.5,
              help="Seconds between MLB.com fetches (>=2.5 enforced).")
@click.option("--limit", type=int, default=250,
              help="GraphQL `limit` arg — Pipeline currently caps at 100 "
                   "(Top-100) but the Top-150/200 publishes later in the "
                   "cycle, so default 250 covers either case.")
def ingest_pipeline_class_cmd(year: int, rate_limit_s: float, limit: int):
    """Scrape MLB Pipeline's draft prospect rankings and populate
    Player + ScoutingGrades. Sibling to `ingest-amateur-class`
    (FanGraphs draft board)."""
    from diamond_projections.pipeline_ingest import ingest_pipeline_class

    if rate_limit_s < 2.5:
        click.echo(f"rate-limit-s={rate_limit_s} < 2.5; bumping to 2.5")
        rate_limit_s = 2.5

    click.echo(f"Ingesting MLB Pipeline {year} draft rankings "
               f"(slug=sel-pr-{year}-draft, rate_limit_s={rate_limit_s})")
    report = ingest_pipeline_class(
        year=year, rate_limit_s=rate_limit_s, limit=limit,
    )

    click.echo()
    click.echo(f"Fetched prospects: {report.fetched_prospects}")
    click.echo(f"  Players created: {report.players_created}")
    click.echo(f"  Players updated: {report.players_updated}")
    click.echo(f"  Players matched existing: "
               f"{report.players_matched_existing}")
    click.echo(f"  ScoutingGrades created: {report.grades_created}")
    click.echo(f"  ScoutingGrades updated: {report.grades_updated}")
    click.echo(f"  ScoutingGrades skipped (FG present, not overwritten): "
               f"{report.grades_skipped_fg}")
    if report.skipped_no_name:
        click.echo(f"  Skipped: no_name={report.skipped_no_name}")
    click.echo()
    click.echo("Top 10 by Pipeline rank:")
    for rank, overall, name, pos in report.top_by_rank:
        ov = f"FV={overall}" if overall is not None else "FV=?"
        click.echo(f"  #{rank:>3} {ov:6s}  {name:30s}  {pos}")
    click.echo()
    click.echo(f"Position dist: {report.position_dist}")
    click.echo(f"Country dist: {report.country_dist}")
    click.echo(f"Missing DOB: {report.no_dob_count}, "
               f"missing Height: {report.no_height_count}, "
               f"missing Scouting grades line: {report.no_grades_count}")


@cli.command("ingest-pipeline-top100")
@click.option("--year", type=int, default=2026,
              help="Top-100 selection year (sel-pr-<year>-top100).")
@click.option("--rate-limit-s", type=float, default=2.5)
def ingest_pipeline_top100_cmd(year: int, rate_limit_s: float):
    """Ingest scouting grades from MLB Pipeline's Top 100 prospects list.

    Unlike the draft-class command, these are already-signed pros
    matched by real MLB ID. Writes ``pipeline_fv`` (and other Pipeline
    grades) into the existing ScoutingGrades row alongside FG's grades.
    Targets the De-Paula-class gap where FG and Pipeline disagree.
    """
    from diamond_projections.pipeline_ingest import ingest_pipeline_top100
    if rate_limit_s < 2.5:
        rate_limit_s = 2.5
    counts = ingest_pipeline_top100(year=year, rate_limit_s=rate_limit_s)
    click.echo(f"Fetched: {counts['fetched']}")
    click.echo(f"  Matched to DB Player: {counts['matched']}")
    click.echo(f"  ScoutingGrades created: {counts['grades_created']}")
    click.echo(f"  ScoutingGrades updated: {counts['grades_updated']}")
    click.echo(f"  ScoutingGrades skipped (FG present, pipeline_fv stamped): "
               f"{counts['grades_skipped_fg']}")
    click.echo(f"  Skipped (no DB match): {counts['skipped_no_match']}")
    click.echo(f"  Skipped (no grades parsed): {counts['skipped_no_grades']}")


@cli.command("fit-ensemble")
def fit_ensemble_cmd():
    """Train the gradient-boosting baseline for each player type and save."""
    from diamond_projections.ensemble import (
        fit_gbm_models, save_gbm,
    )
    from diamond_projections.features import (
        build_hitter_features, build_pitcher_features,
    )
    for ptype, loader in [
        ("hitter", build_hitter_features),
        ("pitcher", build_pitcher_features),
    ]:
        click.echo(f"Training {ptype} GBM...")
        feats = loader(use_cache=True)
        gbm = fit_gbm_models(feats, ptype)
        path = save_gbm(gbm, ptype)
        n_mlber = len(gbm.mlber_models)
        n_star = len(gbm.star_models)
        click.echo(f"  Saved: {path}  "
                   f"(MLBer stages fit: {n_mlber}, Star stages fit: {n_star})")


@cli.command("fit-calibration")
@click.option("--train-until", type=int, default=2010)
@click.option("--holdout-years", type=int, default=4,
              help="Drafts in (train-until, train-until+holdout-years] become "
                   "the calibrator holdout. Default 4 (Tier 6A #5) — drafts >4 "
                   "years past train-until may have stale is_mlber labels.")
@click.option("--n-comps", type=int, default=30)
def fit_calibration(train_until: int, holdout_years: int, n_comps: int):
    """Fit Platt calibrators for P(MLBer) and P(Star) per player type."""
    from diamond_projections.calibrate import fit_calibrator, save_calibrator
    for ptype in ("hitter", "pitcher"):
        cal = fit_calibrator(ptype, train_until=train_until,
                             holdout_years=holdout_years, n_comps=n_comps)
        path = save_calibrator(cal, ptype)
        click.echo(f"Saved {ptype} calibrator: {path}")


@cli.command("prebuild-prospects")
def prebuild_prospects_cmd():
    """Project every current prospect once and persist the result as
    a SQLite table for fast app startup.

    On Streamlit Cloud's free tier (1 vCPU), the live
    ``build_prospects_table`` takes ~2-3 minutes for ~9000 prospects
    on first page load. Pre-building offline + bundling the result
    into the DB snapshot drops first-load to ~5 seconds. Run after
    ``fit-calibration`` and ``fit-observed-outcome`` in the offseason
    refresh so the parquet reflects the latest models.
    """
    from diamond_projections.app_data import (
        build_prospects_table, save_prebuilt_prospects,
    )
    click.echo("Building prospects table (this is the slow part)...")
    df = build_prospects_table()
    click.echo(f"  built {len(df)} prospects")
    save_prebuilt_prospects(df)
    click.echo(f"Saved cached_prospects_table to data/diamond.db")


@cli.command("value")
@click.argument("player")
@click.option("--n-comps", type=int, default=30)
@click.option("--fa-rate", type=float, default=10_000_000.0,
              help="Free-agent $ per WAR.")
def value_cmd(player: str, n_comps: int, fa_rate: float):
    """Estimate a prospect's trade / surplus value from MC WAR bands."""
    from diamond_projections.db import Session
    from diamond_projections.features import build_hitter_features, build_pitcher_features
    from diamond_projections.model import load_comp_model
    from diamond_projections.models import Player
    from diamond_projections.value import value_projection

    sess = Session()
    all_players = sess.query(Player).all()
    sess.close()
    matches = [p for p in all_players if player.lower() in p.name_full.lower()]
    if not matches:
        click.echo(f"No player matching '{player}'.")
        return
    if len(matches) > 1:
        click.echo(f"Multiple matches — use exact name or ID:")
        for m in matches[:10]:
            click.echo(f"  - {m.name_full} (id {m.id})")
        return
    p = matches[0]

    # Try hitter then pitcher
    for ptype in ("hitter", "pitcher"):
        feat = (build_hitter_features(use_cache=True) if ptype == "hitter"
                else build_pitcher_features(use_cache=True))
        rows = feat[feat["player_id"] == p.id]
        if rows.empty:
            continue
        row = rows.sort_values("dev_stage_rank", ascending=False).iloc[0]
        model = load_comp_model(ptype)
        proj = model.project(row, n_comps=n_comps)
        val = value_projection(
            name=p.name_full,
            player_type=ptype,
            career_war_bands=proj["career_war_bands"],
            fa_rate=fa_rate,
        )
        def _m(x):
            return f"${x/1e6:,.1f}M"
        click.echo(f"\n  {val.name} [{val.player_type}]")
        click.echo(f"  Career WAR    P25 {val.career_war_p25:>5.1f} · "
                   f"P50 {val.career_war_p50:>5.1f} · "
                   f"P75 {val.career_war_p75:>5.1f}")
        click.echo(f"  Of which:")
        click.echo(f"    Cost-controlled WAR (first 6 yrs): {val.cost_controlled_war:5.1f}")
        click.echo(f"    Free-agent-years WAR (years 7+):   {val.fa_war:5.1f}")
        click.echo(f"  Surplus value (at ${fa_rate/1e6:.1f}M/WAR):")
        click.echo(f"    Cost-controlled P25: {_m(val.surplus_p25_usd):>8s}")
        click.echo(f"    Cost-controlled P50: {_m(val.expected_surplus_usd - val.qo_value_usd - val.extension_surplus_usd):>8s}")
        click.echo(f"    Cost-controlled P75: {_m(val.surplus_p75_usd):>8s}")
        if val.qo_value_usd > 0 or val.extension_surplus_usd > 0:
            click.echo(f"  + QO option: {_m(val.qo_value_usd):>8s}")
            click.echo(f"  + Extension surplus: {_m(val.extension_surplus_usd):>8s}")
        click.echo(f"  TOTAL EXPECTED: {_m(val.expected_surplus_usd):>8s}")
        return


@cli.command("validate")
@click.option("--as-of-year", type=int, default=2018,
              help="End-of-year we simulate being at. Pool members "
                   "must be matured by this year; holdout drafts are "
                   "in (as_of - lookback, as_of].")
@click.option("--holdout-lookback", type=int, default=5,
              help="How far back from as_of_year to take the holdout.")
@click.option("--maturity-buffer", type=int, default=8,
              help="Years post-draft required to consider a career mature.")
@click.option("--n-comps", type=int, default=30)
@click.option("--output", type=click.Path(), default=None)
@click.option("--freeze-factors/--no-freeze-factors", default=True,
              help="Re-fit MiLBe factors using only data through "
                   "--as-of-year. Turning this off is leaky and only "
                   "useful for A/B comparison against legacy numbers.")
@click.option("--include-stratified/--no-stratified", default=True,
              help="Also report per-stage AUC (matches production calibrator).")
@click.option("--secondary-cohorts", type=str, default="",
              help="Comma-separated as_of_years for secondary cross-era "
                   "validation (e.g. '2020,2015'). Each runs the same "
                   "regime as the primary --as-of-year and appears in a "
                   "'Cross-era' section of the report.")
def validate_cmd(as_of_year: int, holdout_lookback: int,
                 maturity_buffer: int, n_comps: int, output: str | None,
                 freeze_factors: bool, include_stratified: bool,
                 secondary_cohorts: str):
    """Run walk-forward validation and write a markdown report."""
    from pathlib import Path
    from diamond_projections.validate import (
        run_all, run_all_stratified, write_report,
    )

    lo = as_of_year - holdout_lookback + 1
    click.echo(f"Walk-forward: as_of={as_of_year}, "
               f"holdout drafts {lo}-{as_of_year}, "
               f"maturity={maturity_buffer}y, freeze={freeze_factors}")
    headline = run_all(as_of_year=as_of_year,
                       holdout_lookback=holdout_lookback,
                       maturity_buffer=maturity_buffer,
                       n_comps=n_comps, freeze_factors=freeze_factors)
    click.echo("\n--- Headline (idxmax-per-player) ---")
    click.echo(headline.to_string(index=False))

    stratified = None
    if include_stratified:
        stratified = run_all_stratified(
            as_of_year=as_of_year, holdout_lookback=holdout_lookback,
            maturity_buffer=maturity_buffer, n_comps=n_comps,
            freeze_factors=freeze_factors,
        )
        click.echo("\n--- Stratified (per-stage) ---")
        for ptype, res in stratified.items():
            click.echo(f"\n{ptype}:")
            if "error" in res:
                click.echo(f"  ERROR: {res['error']}")
                continue
            for stage, s in res.get("by_stage", {}).items():
                click.echo(f"  {stage:8s}  n={s['n']:4d}  "
                           f"P(MLBer)={s['p_mlber_auc']:.3f}  "
                           f"P(Star)={s['p_star_auc']:.3f}")
            click.echo(f"  pooled    n={res['n_holdout_stratified']:4d}  "
                       f"P(MLBer)={res['p_mlber_auc_pooled']:.3f}  "
                       f"P(Star)={res['p_star_auc_pooled']:.3f}")

    secondary_headlines = []
    if secondary_cohorts:
        for token in secondary_cohorts.split(","):
            token = token.strip()
            if not token:
                continue
            sec_year = int(token)
            click.echo(f"\n--- Secondary cohort as_of={sec_year} ---")
            sec_headline = run_all(
                as_of_year=sec_year,
                holdout_lookback=holdout_lookback,
                maturity_buffer=maturity_buffer,
                n_comps=n_comps, freeze_factors=freeze_factors,
            )
            click.echo(sec_headline.to_string(index=False))
            secondary_headlines.append((sec_year, sec_headline))

    path = write_report(
        headline, stratified=stratified,
        secondary_headlines=secondary_headlines or None,
        out_path=Path(output) if output else None,
    )
    click.echo(f"\nReport: {path}")


# ===========================================================================
# API (Phase 4)
# ===========================================================================
def _default_api_db() -> str:
    import os

    from diamond_projections.config import DATA_DIR

    return os.getenv("DIAMOND_API_DB") or str(DATA_DIR / "diamond.db")


@cli.command("serve-api")
@click.option("--db", "db_path", default=None,
              help="SQLite file to serve (default: $DIAMOND_API_DB or data/diamond.db).")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
@click.option("--reload", is_flag=True, help="Auto-reload on code changes (dev).")
def serve_api(db_path: str | None, host: str, port: int, reload: bool):
    """Serve the v1 API (web/API_CONTRACT.md) from the current projection snapshot."""
    import os

    import uvicorn

    os.environ["DIAMOND_API_DB"] = db_path or _default_api_db()
    click.echo(f"Serving {os.environ['DIAMOND_API_DB']} at http://{host}:{port}/v1")
    uvicorn.run("diamond_projections.api.app:create_app", factory=True,
                host=host, port=port, reload=reload)


@cli.command("load-fixture-snapshot")
@click.option("--db", "db_path", default=None,
              help="SQLite file to write (default: $DIAMOND_API_DB or data/diamond.db).")
@click.option("--fixtures-dir", default=None, help="Default: web/fixtures.")
@click.option("--create-tables", is_flag=True,
              help="Create the snapshot tables if missing (scratch DBs only).")
@click.option("--force", is_flag=True, help="Replace a current snapshot that is real data.")
def load_fixture_snapshot_cmd(db_path: str | None, fixtures_dir: str | None,
                              create_tables: bool, force: bool):
    """Write web/fixtures into the snapshot tables as a fixture snapshot (is_fixture=true)."""
    from sqlalchemy import create_engine

    from diamond_projections.api.fixture_loader import (
        DEFAULT_FIXTURES_DIR,
        load_fixture_snapshot,
    )

    path = db_path or _default_api_db()
    engine = create_engine(f"sqlite:///{path}")
    sid = load_fixture_snapshot(engine, fixtures_dir or DEFAULT_FIXTURES_DIR,
                                create_tables=create_tables, force=force)
    click.echo(f"Loaded fixture snapshot {sid} into {path} (now current)")


if __name__ == "__main__":
    cli()
