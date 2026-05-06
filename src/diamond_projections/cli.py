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
# Cards
# ===========================================================================
@cli.command("generate-cards")
@click.option("--player", type=str, default=None,
              help="Generate card for a specific player (name search).")
@click.option("--player-id", type=int, default=None,
              help="Generate card by exact player ID (disambiguates duplicates).")
@click.option("--player-type", type=click.Choice(["hitter", "pitcher", "both"]),
              default="both")
@click.option("--top-n", type=int, default=DEFAULT_TOP_N)
@click.option("--n-comps", type=int, default=30)
@click.option("--output-dir", type=click.Path(), default=None)
@click.option("--format", "card_format",
              type=click.Choice(["portrait", "square", "landscape", "all"]),
              default="portrait",
              help="Card aspect. 'all' writes portrait/square/landscape each.")
def generate_cards(player: str | None, player_id: int | None,
                   player_type: str, top_n: int,
                   n_comps: int, output_dir: str | None,
                   card_format: str):
    """Generate prospect cards for top prospects or a specific player."""
    from pathlib import Path

    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.cards import render_prospect_card
    from diamond_projections.db import Session
    from diamond_projections.ensemble import load_gbm
    from diamond_projections.features import (
        build_hitter_features, build_pitcher_features, build_production_data,
    )
    from diamond_projections.history import (
        append_snapshot, run_over_run_delta,
    )
    from diamond_projections.model import (
        build_odds_history, headline, load_comp_model, predict_prospects,
    )
    from diamond_projections.models import (
        BattingStats, PitchingStats, Player, ScoutingGrades, Season,
    )

    # Resolve output dir
    from diamond_projections.config import DATA_DIR
    out_dir = Path(output_dir) if output_dir else DATA_DIR / "cards"
    out_dir.mkdir(parents=True, exist_ok=True)

    types = ["hitter", "pitcher"] if player_type == "both" else [player_type]

    # Load player metadata and resolve target player
    session = Session()
    try:
        all_players = session.query(Player).all()
        names = {p.id: p.name_full for p in all_players}
        players_by_id = {p.id: p for p in all_players}

        # Scouting grades
        scouting = {
            sg.player_id: sg
            for sg in session.query(ScoutingGrades).all()
        }

        # Latest season metadata per player (position, org, level, age, team).
        # Use each player's OWN most recent season — not the global max year —
        # because a player might not have a 2026 row yet.
        from sqlalchemy import func, select
        latest_year_per_player = (
            select(Season.player_id, func.max(Season.year).label("max_year"))
            .group_by(Season.player_id)
            .subquery()
        )
        latest_seasons = session.execute(
            select(Season.player_id, Season.team, Season.org, Season.level,
                   Season.position, Season.age, Season.year)
            .join(
                latest_year_per_player,
                (Season.player_id == latest_year_per_player.c.player_id)
                & (Season.year == latest_year_per_player.c.max_year),
            )
        ).all()
        latest_meta: dict[int, dict] = {}
        for pid, team, org, lvl, pos, age, yr in latest_seasons:
            # Keep the HIGHEST-LEVEL stint from their latest year (for players
            # with multiple stints)
            existing = latest_meta.get(pid)
            lvl_rank = {"MLB": 7, "AAA": 6, "AA": 5, "A+": 4, "A": 3,
                        "Rookie": 2, "College": 1}
            new_rank = lvl_rank.get(lvl, 0)
            if existing and lvl_rank.get(existing["level"], 0) >= new_rank:
                continue
            latest_meta[pid] = {
                "team": team or "", "org": org or team or "",
                "level": lvl or "", "position": pos or "",
                "age": age or "", "year": yr,
            }

        # MLB-debut + career-MLB-usage lookup for each player
        mlb_debut: dict[int, dict] = {}
        # Hitters
        hitter_mlb = session.execute(
            select(Season.player_id, func.min(Season.year).label("debut"),
                   func.sum(BattingStats.pa).label("pa"))
            .join(Season.batting)
            .where(Season.level == "MLB")
            .group_by(Season.player_id)
        ).all()
        for pid, debut, pa in hitter_mlb:
            mlb_debut[pid] = {
                "debut_year": int(debut),
                "usage": f"{int(pa)} PA" if pa else None,
            }
        # Pitchers
        pitcher_mlb = session.execute(
            select(Season.player_id, func.min(Season.year).label("debut"),
                   func.sum(PitchingStats.ip).label("ip"))
            .join(Season.pitching)
            .where(Season.level == "MLB")
            .group_by(Season.player_id)
        ).all()
        for pid, debut, ip in pitcher_mlb:
            mlb_debut[pid] = {
                "debut_year": int(debut),
                "usage": f"{int(ip)} IP" if ip else None,
            }

        target_pid = None
        if player_id is not None:
            p = players_by_id.get(player_id)
            if not p:
                click.echo(f"No player with id {player_id}.")
                return
            target_pid = player_id
            click.echo(f"Generating card for {p.name_full} (id {player_id})...")
        elif player:
            # Prefer exact (case-insensitive) name matches. If none, fall back
            # to substring match. Show all collisions with IDs so the user can
            # rerun with --player-id.
            lowered = player.lower().strip()
            exact = [p for p in all_players
                     if p.name_full.lower() == lowered]
            if len(exact) == 1:
                target_pid = exact[0].id
                click.echo(f"Generating card for {exact[0].name_full}...")
            elif len(exact) > 1:
                click.echo(f"Multiple exact matches for '{player}':")
                for m in exact:
                    click.echo(f"  - {m.name_full} (ID: {m.id}, "
                               f"draft {m.draft_year or 'N/A'}, "
                               f"country {m.country or 'N/A'})")
                click.echo("Re-run with --player-id <ID>.")
                return
            else:
                matches = [p for p in all_players
                           if lowered in p.name_full.lower()]
                if not matches:
                    click.echo(f"No player matching '{player}'.")
                    return
                if len(matches) == 1:
                    target_pid = matches[0].id
                    click.echo(f"Generating card for {matches[0].name_full}...")
                else:
                    click.echo(f"Multiple substring matches for '{player}':")
                    for m in matches[:10]:
                        click.echo(f"  - {m.name_full} (ID: {m.id}, "
                                   f"draft {m.draft_year or 'N/A'}, "
                                   f"country {m.country or 'N/A'})")
                    click.echo("Re-run with --player-id <ID>.")
                    return
    finally:
        session.close()

    # Run predictions for each player type
    cards_rendered = 0
    for ptype in types:
        model = load_comp_model(ptype)
        if model is None:
            click.echo(f"No {ptype} comp model — skipping.")
            continue
        # Optional GBM baseline — if present, project_ensemble blends
        # the comp and GBM probabilities for P(MLBer) / P(Star).
        gbm = load_gbm(ptype)

        feat_df = (build_hitter_features(use_cache=True) if ptype == "hitter"
                   else build_pitcher_features(use_cache=True))
        if feat_df.empty:
            continue

        # Target: either a specific player or top prospects
        if target_pid is not None:
            rows = feat_df[feat_df["player_id"] == target_pid]
            if rows.empty:
                continue
            # most recent dev stage
            latest = rows.sort_values("dev_stage_rank", ascending=False).head(1)
        else:
            active = feat_df[~feat_df["has_outcome"]]
            latest = (active.sort_values("dev_stage_rank", ascending=False)
                      .groupby("player_id").first().reset_index())
            # Project and keep top_n by P(MLBer)
            tmp = predict_prospects(model, latest, n_comps=n_comps)
            tmp = tmp.sort_values("p_mlber", ascending=False).head(top_n)
            keep = set(tmp["player_id"])
            latest = latest[latest["player_id"].isin(keep)]

        # Build production data for all target players
        target_pids = set(latest["player_id"].astype(int))
        click.echo(f"Building production data for {len(target_pids)} {ptype}s...")
        prod = build_production_data(target_pids, player_type=ptype)

        # Calibrator is now enabled by default. Trained on drafts ≤ 2010
        # with a 5-year holdout (2011-2015) — those cohorts are 11+
        # years into their careers and have largely played out. Applied
        # AFTER the GBM blend so both ensemble and calibration are live.
        calibrator = load_calibrator(ptype)

        # Tier-8 observed-outcome likelihood (Bayesian update for
        # in-MLB prospects). Sits AFTER the calibrator so it operates
        # on calibrated probabilities. ``observed_stats_by_pid`` is the
        # per-player MLB rate-stat cache, pre-fetched once per type.
        from diamond_projections.observed_outcome import (
            _observed_bat_cache, _observed_pit_cache, load_likelihood,
        )
        likelihood = load_likelihood(ptype)
        observed_stats_by_pid: dict[int, dict] = {}
        if likelihood is not None:
            obs_df = (_observed_bat_cache(session) if ptype == "hitter"
                      else _observed_pit_cache(session))
            if not obs_df.empty:
                for _, r in obs_df.iterrows():
                    observed_stats_by_pid[int(r["player_id"])] = {
                        k: (None if pd.isna(v) else float(v))
                        for k, v in r.items() if k != "player_id"
                    }

        # Render each card
        for _, row in latest.iterrows():
            pid = int(row["player_id"])
            player_obj = players_by_id.get(pid)
            if not player_obj:
                continue

            # Project
            proj = model.project(row, n_comps=n_comps)
            # Blend with GBM baseline if available (P(MLBer), P(Star) only;
            # tier distribution stays from the comp model).
            # Optimal comp_weight from walk-forward grid search:
            # hitter ~0.3, pitcher ~0.4; single value of 0.4 is a
            # reasonable compromise. GBM lifts hitter P(MLBer) AUC
            # from 0.93 → 0.96, pitcher from 0.89 → 0.90.
            #
            # Foreign-pro bypass mirrors app_data._calibrated_project
            # (commit 6fd70a7): when is_foreign_pro_origin and the
            # selected row is at AAA-equiv (NPB) or below, skip GBM +
            # calibrator + soft Tier 8. They were fit on populations
            # that don't represent foreign-pro NPB-stage cases. Only
            # the Tier 8 hard floor fires.
            is_foreign_pro = bool(
                float(row.get("is_foreign_pro_origin", 0) or 0) > 0
            )
            level_rank_now = row.get("highest_level_rank")
            skip_gbm_and_cal = is_foreign_pro and (
                level_rank_now is None or float(level_rank_now) <= 5
            )

            if gbm is not None and not skip_gbm_and_cal:
                from diamond_projections.ensemble import predict_ensemble
                proj = predict_ensemble(model, gbm, row,
                                        n_comps=n_comps, comp_weight=0.4)
                # Reconcile tier distribution with blended MLBer/Star
                # probabilities (maintain relative shape within each band).
                tp = dict(proj["tier_probs"])
                raw_star = tp.get("Elite", 0) + tp.get("All-Star", 0)
                raw_mlber = 1.0 - tp.get("Bust", 0)
                if raw_star > 0 and proj["p_star"] >= 0:
                    k = proj["p_star"] / raw_star
                    tp["Elite"] *= k
                    tp["All-Star"] *= k
                if raw_mlber > 0 and proj["p_mlber"] >= 0:
                    new_mid = max(0.0, proj["p_mlber"] - proj["p_star"])
                    raw_mid = tp.get("Starter", 0) + tp.get("Platoon-Bench", 0)
                    if raw_mid > 0:
                        k2 = new_mid / raw_mid
                        tp["Starter"] *= k2
                        tp["Platoon-Bench"] *= k2
                tp["Bust"] = max(0.0, 1.0 - proj["p_mlber"])
                s = sum(tp.values())
                if s > 0:
                    tp = {k: v / s for k, v in tp.items()}
                proj["tier_probs"] = tp

            # Apply calibration after any GBM blend. Isotonic calibrator
            # re-anchors P(MLBer) and P(Star) against the empirical rates
            # in the 2011–2015 holdout, then rescales the tier
            # distribution to match.
            if calibrator is not None and not skip_gbm_and_cal:
                proj["tier_probs"] = calibrator.transform_tier_probs(
                    proj["tier_probs"],
                    level_rank=level_rank_now,
                    fg_fv=row.get("fg_fv"),
                    dev_stage=row.get("dev_stage"),
                )
            # Tier-8 observed-outcome update goes LAST so it operates on
            # the already-calibrated (and FV-prior-blended) probabilities.
            # In the foreign-pro bypass case, only the hard floor fires.
            obs_stats = observed_stats_by_pid.get(pid) if likelihood else None
            if likelihood is not None and obs_stats is not None:
                if skip_gbm_and_cal:
                    from diamond_projections.app_data import (
                        _apply_hard_floor_only,
                    )
                    proj["tier_probs"] = _apply_hard_floor_only(
                        likelihood, proj["tier_probs"], obs_stats,
                    )
                else:
                    proj["tier_probs"] = likelihood.update_with_hard_floor(
                        proj["tier_probs"], obs_stats,
                    )
            proj["p_mlber"] = 1.0 - proj["tier_probs"].get("Bust", 0.0)
            proj["p_star"] = (
                proj["tier_probs"].get("Elite", 0.0)
                + proj["tier_probs"].get("All-Star", 0.0)
            )
            hl, hl_tier = headline(proj["tier_probs"])
            # Odds history
            history = build_odds_history(model, feat_df, pid, n_comps=n_comps)
            # Calibrate each stage in the history so the trajectory
            # bars stay consistent with the calibrated headline. Use
            # the per-stage level_rank so earlier stages (lower level)
            # can get a different (more aggressive) shrinkage. Tier-8
            # is applied ONLY at the latest stage — earlier stages
            # reflect "what we'd have predicted at that point in time"
            # and weren't subject to today's MLB rate-stat evidence.
            if calibrator is not None:
                _TIER_KEY = {
                    "Elite": "p_elite", "All-Star": "p_allstar",
                    "Starter": "p_starter", "Platoon-Bench": "p_platoon",
                    "Bust": "p_bust",
                }
                # Lookup per-stage level_rank from feat_df
                stage_level = {
                    r["dev_stage"]: r.get("highest_level_rank")
                    for _, r in feat_df[
                        feat_df["player_id"] == pid
                    ].iterrows()
                }
                # FV is a player-level attribute, constant across stages.
                fg_fv = row.get("fg_fv")
                latest_stage = row.get("dev_stage")
                cal_history = []
                for entry in history:
                    entry_probs = {
                        t: entry.get(_TIER_KEY[t], 0) or 0
                        for t in _TIER_KEY
                    }
                    entry_level = stage_level.get(entry.get("dev_stage"))
                    cal_probs = calibrator.transform_tier_probs(
                        entry_probs,
                        level_rank=entry_level,
                        fg_fv=fg_fv,
                        dev_stage=entry.get("dev_stage"),
                    )
                    if (likelihood is not None and obs_stats is not None
                            and entry.get("dev_stage") == latest_stage):
                        cal_probs = likelihood.update_with_hard_floor(
                            cal_probs, obs_stats,
                        )
                    new_entry = dict(entry)
                    for t, k in _TIER_KEY.items():
                        new_entry[k] = cal_probs[t]
                    cal_history.append(new_entry)
                history = cal_history

            # Cohort drift: compute career WAR at each dev stage, then
            # flag a meaningful delta between last-stage and current.
            drift_info = None
            if len(history) >= 2:
                rows_for_player = feat_df[feat_df["player_id"] == pid]
                rows_for_player = rows_for_player.sort_values("dev_stage_rank")
                if len(rows_for_player) >= 2:
                    prev_row = rows_for_player.iloc[-2]
                    prev_proj = model.project(prev_row, n_comps=n_comps)
                    prev_career = (prev_proj.get("tier_conditional_war", {})
                                   .get("Platoon-Bench", {})
                                   .get("career")
                                   or prev_proj.get("projected_career_war", 0))
                    curr_career = (proj.get("tier_conditional_war", {})
                                   .get("Platoon-Bench", {})
                                   .get("career")
                                   or proj.get("projected_career_war", 0))
                    delta = curr_career - prev_career
                    if abs(delta) >= 3.0:
                        drift_info = {
                            "delta_career_war": float(delta),
                            "direction": "up" if delta > 0 else "down",
                            "prev_stage": prev_row.get("dev_stage"),
                        }

            # Run-over-run delta (cross-run, not cross-stage): pulls the
            # most recent prior snapshot from projection_history.jsonl.
            run_delta = run_over_run_delta(pid, proj)

            # Top comps — format for card display
            comp_rows = []
            if proj.get("comps") is not None and not proj["comps"].empty:
                for _, c in proj["comps"].head(3).iterrows():
                    comp_rows.append({
                        "name": names.get(int(c["player_id"]),
                                          f"id:{int(c['player_id'])}"),
                        "similarity": float(c.get("similarity", 0.0)),
                        "tier": c.get("tier", "Bust"),
                        "career_war": float(c.get("career_war", 0.0) or 0.0),
                    })

            # Confidence from mean similarity of top-N comps. Thresholds
            # chosen so that on the current prospect distribution we get
            # roughly 20% High / 60% Medium / 20% Low — matches intuition
            # that High should flag genuinely-tight comps, not the whole
            # top half of matches. Empirically measured after the 75th-
            # percentile scale change: both hitter and pitcher mean-top-30
            # similarity has p20≈0.56 and p80≈0.72.
            comp_conf = None
            if proj.get("comps") is not None and not proj["comps"].empty:
                mean_sim = float(proj["comps"]["similarity"].mean())
                if mean_sim >= 0.72:
                    comp_conf = "High"
                elif mean_sim >= 0.55:
                    comp_conf = "Medium"
                else:
                    comp_conf = "Low"

            # Player bio
            meta = latest_meta.get(pid, {})
            sg = scouting.get(pid)
            debut_info = mlb_debut.get(pid) or {}

            player_data = {
                "name": names.get(pid, f"Player {pid}"),
                "mlb_id": player_obj.mlb_id,
                "position": meta.get("position") or player_obj.primary_position or "?",
                "age": meta.get("age") or "?",
                "org": meta.get("org", ""),
                "team": meta.get("team", ""),
                "level": meta.get("level", ""),
                "draft_year": player_obj.draft_year or "",
                "is_international": player_obj.draft_year is None,
                "signing_bonus": player_obj.signing_bonus,
                "country": player_obj.country,
                "height_inches": player_obj.height_inches,
                "weight_lbs": player_obj.weight_lbs,
                "player_type": ptype,
                # MLB-debut info
                "mlb_debut_year": debut_info.get("debut_year"),
                "mlb_usage": debut_info.get("usage"),
                # Scouting grades (still stored though no longer displayed)
                "school_type": sg.school_type if sg else None,
                "fg_fv": sg.fv if sg else None,
                "hit_future": sg.hit_future if sg else None,
                "raw_future": sg.raw_future if sg else None,
                "spd_future": sg.spd_future if sg else None,
                "fld_future": sg.fld_future if sg else None,
                "game_future": sg.game_future if sg else None,
                "fb_grade": sg.fb_grade if sg else None,
                "cmd_grade": sg.cmd_grade if sg else None,
            }

            projection_data = {
                "tier_probs": proj["tier_probs"],
                "p_mlber": proj["p_mlber"],
                "p_star": proj["p_star"],
                "projected_career_war": proj["projected_career_war"],
                "projected_peak_war": proj["projected_peak_war"],
                "conditional_career_war": proj.get("conditional_career_war"),
                "conditional_peak_war": proj.get("conditional_peak_war"),
                "tier_conditional_war": proj.get("tier_conditional_war"),
                "career_war_bands": proj.get("career_war_bands"),
                "peak_war_bands": proj.get("peak_war_bands"),
                "career_war_samples": proj.get("career_war_samples"),
                "peak_war_samples": proj.get("peak_war_samples"),
                "role_tier": proj["role_tier"],
                "n_comps_used": proj["n_comps_used"],
                "headline": hl,
                "headline_tier": hl_tier,
                "comp_confidence": comp_conf,
                "drift": drift_info,
                "run_delta": run_delta,
                "milbe_woba": row.get("milbe_woba") if ptype == "hitter" else None,
                "milbe_fip": row.get("milbe_fip") if ptype == "pitcher" else None,
                "k_pct": row.get("k_pct"),
                "bb_pct": row.get("bb_pct"),
                "age_vs_level": row.get("age_vs_level"),
                "highest_level": row.get("highest_level"),
            }

            safe = player_data["name"].replace(" ", "_").replace("/", "_").lower()
            formats = (["portrait", "square", "landscape"]
                       if card_format == "all" else [card_format])
            for fmt in formats:
                suffix = "" if fmt == "portrait" else f".{fmt}"
                try:
                    render_prospect_card(
                        player_data=player_data,
                        projection=projection_data,
                        odds_history=history,
                        production=prod.get(pid),
                        comps=comp_rows,
                        output_path=out_dir / f"{safe}{suffix}.png",
                        model_version=MODEL_VERSION,
                        card_format=fmt,
                    )
                    cards_rendered += 1
                except Exception as e:
                    logger.exception("Failed to render %s (%s): %s",
                                     player_data["name"], fmt, e)
            # Persist this run's projection for next-run delta.
            try:
                append_snapshot(pid, projection_data)
            except Exception as e:
                logger.debug("Could not append history: %s", e)

    click.echo(f"\nGenerated {cards_rendered} cards.")
    if cards_rendered > 0:
        click.echo(f"Saved to: {out_dir}")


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
        "projected_career_war", "projected_peak_war", "upside",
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
@cli.command("ingest-injuries")
@click.argument("path", type=click.Path(exists=True))
def ingest_injuries(path: str):
    """Load injury records from a CSV into the player_injuries table."""
    from diamond_projections.injury_loader import load_injury_csv
    n = load_injury_csv(path)
    click.echo(f"Ingested {n} injury rows.")


@cli.command("ingest-intl")
@click.argument("path", type=click.Path(exists=True))
@click.option("--type", "kind", type=click.Choice(["batting", "pitching"]),
              default="batting")
def ingest_intl(path: str, kind: str):
    """Load NPB/KBO/CPBL/Cuban batting or pitching stats from a CSV."""
    from diamond_projections.intl_loader import (
        load_intl_batting_csv, load_intl_pitching_csv,
    )
    n = (load_intl_batting_csv(path) if kind == "batting"
         else load_intl_pitching_csv(path))
    click.echo(f"Ingested {n} international {kind} rows.")


@cli.command("ingest-statcast")
@click.option("--start", type=int, default=2016, help="First season.")
@click.option("--end", type=int, default=None, help="Last season (inclusive).")
@click.option("--kind", type=click.Choice(["batting", "pitching", "both"]),
              default="both")
def ingest_statcast(start: int, end: int | None, kind: str):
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
            n = fetch_savant_batting_leaderboard(yr)
            click.echo(f"  Ingested {n} batter rows.")
            total += n
        if kind in ("pitching", "both"):
            click.echo(f"Savant pitching {yr}...")
            n = fetch_savant_pitching_leaderboard(yr)
            click.echo(f"  Ingested {n} pitcher rows.")
            total += n
    click.echo(f"Total ingested: {total}")


@cli.command("backfill-bonuses")
@click.option("--years", type=str, default="2005-2014",
              help="Year range, e.g. '2005-2014' or '2010-2012' or '2014'.")
@click.option("--max-round", type=int, default=15,
              help="Skip rounds past this. Default 15 (≥90% of bonus signal).")
@click.option("--rate-limit-s", type=float, default=1.5,
              help="Seconds between requests to baseball-reference.com.")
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


@cli.command("ingest-international")
@click.option("--leagues", type=str, default="JPPL,JPCL,KBO,CPBL,LMB",
              help="Comma-separated BR league codes. JPPL+JPCL=NPB.")
@click.option("--rate-limit-s", type=float, default=5.0,
              help="Seconds between BR requests (search + fetch).")
@click.option("--limit", type=int, default=None,
              help="Cap candidate count (testing / partial runs).")
@click.option("--name-seeds-file", type=str, default=None,
              help="Path to a newline-separated file of player names to "
                   "ingest in addition to country-based candidates "
                   "(useful for non-Mexican LMB veterans).")
@click.option("--only-existing", is_flag=True, default=False,
              help="Restrict the candidate pool to players who already "
                   "have at least one international_seasons row. Useful "
                   "for column backfills (refreshes existing rows in "
                   "place rather than re-scanning country buckets).")
def ingest_international_cmd(leagues: str, rate_limit_s: float,
                             limit: int | None,
                             name_seeds_file: str | None,
                             only_existing: bool):
    """Scrape NPB / KBO / CPBL / LMB stats from Baseball Reference register
    pages and populate the international_* schema. Idempotent."""
    from diamond_projections.international_ingest import ingest

    leagues_list = [l.strip().upper() for l in leagues.split(",") if l.strip()]
    click.echo(f"Ingesting leagues: {leagues_list}")
    if limit:
        click.echo(f"  capped at {limit} candidates (test mode)")

    name_seeds: list[str] | None = None
    if name_seeds_file:
        with open(name_seeds_file) as f:
            name_seeds = [
                line.strip() for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
        click.echo(f"  + {len(name_seeds)} name-seed candidates "
                   f"from {name_seeds_file}")

    report = ingest(leagues=leagues_list, rate_limit_s=rate_limit_s,
                    limit=limit, name_seeds=name_seeds,
                    only_existing=only_existing)

    click.echo()
    click.echo(f"Candidates: {report.candidates}")
    click.echo(f"  Resolved BR register IDs: {report.resolved}")
    click.echo(f"  Pages fetched: {report.fetched_pages}")
    click.echo(f"  Inserted seasons: {report.inserted_seasons}")
    click.echo(f"  Inserted stats rows: {report.inserted_stats}")
    click.echo(f"  Skipped (no register ID): "
               f"{len(report.skipped_no_register_id)}")
    click.echo(f"  Skipped (no foreign-pro rows): "
               f"{len(report.skipped_no_foreign_rows)}")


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


@cli.command("fit-observed-outcome")
@click.option("--as-of-year", type=int, default=None,
              help="Freeze stats at this year (default: current year).")
@click.option("--maturity-years", type=int, default=10,
              help="Players whose first MLB year is later than "
                   "as_of_year - maturity_years are excluded (their "
                   "tier label is still shifting).")
def fit_observed_outcome(as_of_year: int | None, maturity_years: int):
    """Fit Tier-8 per-tier observed-outcome likelihoods."""
    from diamond_projections.db import Session
    from diamond_projections.observed_outcome import (
        fit_observed_outcome_models, save_likelihood,
    )
    sess = Session()
    try:
        models = fit_observed_outcome_models(
            sess, as_of_year=as_of_year, maturity_years=maturity_years,
        )
    finally:
        sess.close()
    for ptype, lk in models.items():
        path = save_likelihood(lk, ptype)
        click.echo(
            f"Saved {ptype} likelihood: {path} "
            f"(n_fit={lk.n_fit}, tiers={list(lk.tier_params)})"
        )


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
@click.option("--include-tier8/--no-tier8", default=False,
              help="Also report Tier 8 effect (raw vs raw+Bayesian update).")
def validate_cmd(as_of_year: int, holdout_lookback: int,
                 maturity_buffer: int, n_comps: int, output: str | None,
                 freeze_factors: bool, include_stratified: bool,
                 include_tier8: bool):
    """Run walk-forward validation and write a markdown report."""
    from pathlib import Path
    from diamond_projections.validate import (
        run_all, run_all_stratified, run_tier8, write_report,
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

    tier8 = None
    if include_tier8:
        tier8 = run_tier8(
            as_of_year=as_of_year, holdout_lookback=holdout_lookback,
            maturity_buffer=maturity_buffer, n_comps=n_comps,
            freeze_factors=freeze_factors,
        )
        click.echo("\n--- Tier 8 effect ---")
        click.echo(tier8.to_string(index=False))

    path = write_report(
        headline, stratified=stratified, tier8=tier8,
        out_path=Path(output) if output else None,
    )
    click.echo(f"\nReport: {path}")


if __name__ == "__main__":
    cli()
