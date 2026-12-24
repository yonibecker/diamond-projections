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


@cli.command("ingest-transactions")
@click.option("--since", type=click.DateTime(formats=["%Y-%m-%d"]), default=None,
              help="First date (default: a week before the newest stored move, "
                   "or Sept 1 of the last season when empty).")
def ingest_transactions_cmd(since):
    """Pull MLB StatsAPI roster moves (signings, trades, claims, releases,
    retirements) into ``transactions``. Idempotent on the transaction id."""
    from diamond_projections.db import engine
    from diamond_projections.transaction_ingest import ingest_transactions
    c = ingest_transactions(engine, start=since.date() if since else None)
    click.echo(f"Transactions {c['start']}..{c['end']}: {c['rows']} rows "
               f"({c['affiliated']} involving an MLB organization)")
    # Current 40-man rosters (options, team pages). Non-fatal: the snapshot
    # falls back to inferring 40-man membership.
    from diamond_projections.transaction_ingest import ingest_40man
    try:
        click.echo(f"40-man rosters: {ingest_40man(engine)} players")
    except Exception as e:  # noqa: BLE001
        click.echo(f"40-man rosters skipped: {e}", err=True)


@cli.command("ingest-standings")
@click.option("--season", type=int, default=None, help="Default: this calendar year.")
def ingest_standings_cmd(season):
    """Current MLB records from StatsAPI: how much of the season is left
    (in-season projections) and the projected standings' starting point."""
    from datetime import date
    from diamond_projections.db import engine
    from diamond_projections.transaction_ingest import ingest_standings
    season = season or date.today().year
    click.echo(f"Standings {season}: {ingest_standings(engine, season)} clubs")


@cli.command("contracts-stale")
def contracts_stale_cmd():
    """List clubs whose saved payroll page has changed since it was saved
    (MLB signings, trades, claims, 40-man adds, releases, retirements).
    Re-save those pages and run ``ingest-contracts --from-dir``."""
    import pandas as pd
    from diamond_projections.db import engine
    from diamond_projections.snapshot import SLUG_TO_ABBR
    from diamond_projections.transaction_ingest import stale_contract_orgs
    tx = pd.read_sql("select * from transactions", engine)
    con = pd.read_sql("select mlb_id, team, as_of from contracts", engine)
    stale = stale_contract_orgs(tx, con)
    if not stale:
        click.echo("All payroll pages are current.")
        return
    slug = {a: s for s, a in SLUG_TO_ABBR.items()}
    click.echo(f"{len(stale)} payroll pages changed since saved "
               f"(re-save: {' '.join(slug[o] for o in stale)}):")
    for org, moves in stale.items():
        click.echo(f"  {org} ({slug[org]}): {len(moves)} moves, e.g. {moves[-1]}")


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
              help="Debug: project only a random N players per type. The partial "
                   "snapshot is written but never made current, and it prunes nothing.")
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
