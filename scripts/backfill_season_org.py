"""One-shot backfill of ``Season.org`` from team names.

Wave 6 (shipped 2026-05-06). Pre-fix: every Season row had org=NULL
because the ingestion path that populates ``parentOrgName`` was added
after the bulk of the data was already in. The runtime workaround in
``app_data.load_team_parent_map`` resolved this on read; this script
persists the mapping into the DB so SQL-level org filters work
without the workaround.

Strategy:
  1. MLB-level rows: org = team_name (an MLB team IS its own org).
  2. Other-level rows: org = parent_map[team] from the current
     `team_parent_map.json` (last refreshed from MLB Stats API).

**Known limitation — not year-aware.** Affiliations change. Astros'
Texas League affiliate switched from Round Rock to Corpus Christi
in 2024; using the current map for 2010-2023 Round Rock rows would
incorrectly tag them as Astros' AAA when they were actually Astros'
AAA at the time, but Round Rock's prior affiliations (Astros 2000-
2010, Rangers 2011-2018, Astros 2019-) WOULD get the wrong stamp
during the Rangers era. ~10-15% of minor-league rows in pre-2024
era will be approximate.

The right fix is a year-aware affiliation history (PDP shuffle data
from MiLB.com / Wikipedia per-year). This script's pragmatic V1 is
"better than NULL" — it gets ~80% of rows correctly and the
remainder is a known-limitation residual.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/backfill_season_org.py [--dry-run]
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError

from diamond_projections.app_data import load_team_parent_map
from diamond_projections.db import Session
from diamond_projections.models import Season

logger = logging.getLogger("backfill_season_org")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")


# Manual overrides for known minor-league affiliations not in the
# current MLB-Stats-API parent_map (which covers 2020+ affiliates).
# These are stable historical affiliations from the pre-2021 PDP era,
# enough to fill the high-volume unmapped buckets without needing
# year-aware history.
_MANUAL_OVERRIDES = {
    # AA — Eastern / Southern leagues, mid-2010s era
    "Bowie Baysox":         "Baltimore Orioles",   # O's AA 1993-2024
    "Rome Braves":          "Atlanta Braves",      # Braves A-ball 2003-2020
    "Carolina Mudcats":     "Milwaukee Brewers",   # Brewers A 2017+
    "Tennessee Smokies":    "Chicago Cubs",         # Cubs AA 2007-present
    "Lynchburg Hillcats":   "Cleveland Guardians",  # Cleveland A 2015+
    "Mississippi Braves":   "Atlanta Braves",      # Braves AA 2005-2021
    "Modesto Nuts":         "Seattle Mariners",     # Mariners A 2017+
    "Trenton Thunder":      "New York Yankees",     # Yankees AA 2003-2020
    # AAA — pre-2021 era affiliates
    "Pawtucket Red Sox":    "Boston Red Sox",       # Red Sox AAA, moved to Worcester 2021
    # GCL / FCL — affiliates by team name
    "GCL Marlins":          "Miami Marlins",
    "GCL Yankees":          "New York Yankees",
    "GCL Red Sox":          "Boston Red Sox",
    "GCL Cardinals":        "St. Louis Cardinals",
    "GCL Mets":             "New York Mets",
    "GCL Tigers":           "Detroit Tigers",
    "GCL Blue Jays":        "Toronto Blue Jays",
    "GCL Phillies":         "Philadelphia Phillies",
    "GCL Twins":            "Minnesota Twins",
    "GCL Pirates":          "Pittsburgh Pirates",
    "GCL Astros":           "Houston Astros",
    "GCL Rays":             "Tampa Bay Rays",
    "GCL Nationals":        "Washington Nationals",
    "GCL Braves":           "Atlanta Braves",
    "GCL Orioles":          "Baltimore Orioles",
    # Other notable historical names
    "Hagerstown Suns":      "Washington Nationals",
    "Lakewood BlueClaws":   "Philadelphia Phillies",
    "Hickory Crawdads":     "Texas Rangers",
    "West Virginia Power":  "Pittsburgh Pirates",
    "Lexington Legends":    "Kansas City Royals",
    "Kane County Cougars":  "Arizona Diamondbacks",
    "Wisconsin Timber Rattlers": "Milwaukee Brewers",
    "Buffalo Bisons":       "Toronto Blue Jays",
    "Pulaski Yankees":      "New York Yankees",
    # Round-2 manual additions surfaced by the first backfill pass
    "Olmecas de Tabasco":   "Mexican League",        # LMB independent
    "Tampa Yankees":        "New York Yankees",
    "Potomac Nationals":    "Washington Nationals",
    "Salem Red Sox":        "Boston Red Sox",
    "Colorado Springs Sky Sox": "Milwaukee Brewers",  # 2015-2018, was Brewers AAA
    "AZL Mariners":         "Seattle Mariners",
    "AZL Cubs":             "Chicago Cubs",
    "AZL Rangers":          "Texas Rangers",
    "AZL Athletics":        "Athletics",
    "AZL D-backs":          "Arizona Diamondbacks",
    "AZL Brewers":          "Milwaukee Brewers",
    "AZL Royals":           "Kansas City Royals",
    "AZL Padres":           "San Diego Padres",
    "AZL White Sox":        "Chicago White Sox",
    "AZL Giants":           "San Francisco Giants",
    "AZL Indians":          "Cleveland Guardians",
    "AZL Dodgers":          "Los Angeles Dodgers",
    "AZL Reds":             "Cincinnati Reds",
    "Las Vegas 51s":        "New York Mets",          # 2013-2018, then Athletics 2019+
    "Fort Myers Miracle":   "Minnesota Twins",
    "Salt River Rafters":   None,                      # AFL, no parent
    "Inland Empire 66ers":  "Los Angeles Angels",
    "Stockton Ports":       "Oakland Athletics",
    "Kannapolis Intimidators": "Chicago White Sox",
    "Charleston RiverDogs":  "Tampa Bay Rays",
    "Greensboro Grasshoppers": "Pittsburgh Pirates",
    "Wilmington Blue Rocks": "Washington Nationals",
    "Frederick Keys":       "Baltimore Orioles",
    "High Desert Mavericks": "Texas Rangers",
    "Bakersfield Blaze":    "Cincinnati Reds",
    "Lake Elsinore Storm":  "San Diego Padres",
    "Vermont Lake Monsters": "Oakland Athletics",
    "Lansing Lugnuts":      "Toronto Blue Jays",       # was Blue Jays A 2005-2020
    "South Bend Cubs":      "Chicago Cubs",
    "Quad Cities River Bandits": "Houston Astros",     # was Astros A 2013-2020
    "Cedar Rapids Kernels": "Minnesota Twins",
    "Burlington Bees":      "Los Angeles Angels",
    "Beloit Snappers":      "Oakland Athletics",       # was A's A 2013-2020
    "Clinton LumberKings":  "Seattle Mariners",
    "Helena Brewers":       "Milwaukee Brewers",
    "Greenville Drive":     "Boston Red Sox",
    "Charlotte Stone Crabs": "Tampa Bay Rays",
    "Brevard County Manatees": "Milwaukee Brewers",
    "Daytona Cubs":         "Chicago Cubs",
    "Daytona Tortugas":     "Cincinnati Reds",
    "Salt Lake Bees":       "Los Angeles Angels",
    "Tacoma Rainiers":      "Seattle Mariners",
    "Round Rock Express":   "Texas Rangers",            # was Rangers AAA 2011-2018
    "Reno Aces":            "Arizona Diamondbacks",
    "Sacramento River Cats": "San Francisco Giants",
    "Jackson Generals":     "Arizona Diamondbacks",
    "Frisco RoughRiders":   "Texas Rangers",
    "Midland RockHounds":   "Oakland Athletics",
    "Northwest Arkansas Naturals": "Kansas City Royals",
    "Springfield Cardinals": "St. Louis Cardinals",
    "Corpus Christi Hooks": "Houston Astros",
    "Erie SeaWolves":       "Detroit Tigers",
    "Harrisburg Senators":  "Washington Nationals",
    "Hartford Yard Goats":  "Colorado Rockies",
    "Reading Fightin Phils": "Philadelphia Phillies",
    "New Hampshire Fisher Cats": "Toronto Blue Jays",
    "Portland Sea Dogs":    "Boston Red Sox",
    "Richmond Flying Squirrels": "San Francisco Giants",
    "Rocket City Trash Pandas": "Los Angeles Angels",
    "Somerset Patriots":    "New York Yankees",
}


def backfill(dry_run: bool = False) -> dict:
    """Backfill Season.org. Returns {n_total, n_mlb, n_minor_mapped,
    n_unmapped, n_changed}.
    """
    parent_map = dict(load_team_parent_map())  # copy
    # Drop None overrides (e.g., AFL teams with no parent org).
    overrides = {k: v for k, v in _MANUAL_OVERRIDES.items() if v}
    parent_map.update(overrides)
    logger.info("Parent map: %d entries (incl. %d manual overrides)",
                len(parent_map), len(overrides))

    counts = {
        "n_total": 0,
        "n_already_set": 0,
        "n_mlb": 0,
        "n_minor_mapped": 0,
        "n_unmapped": 0,
        "n_changed": 0,
    }
    unmapped_teams: dict[str, int] = defaultdict(int)

    session = Session()
    try:
        # Pull (id, level, team, current_org). Iterating ~280K rows is
        # tolerable in memory (~30MB).
        stmt = select(Season.id, Season.level, Season.team, Season.org)
        rows = session.execute(stmt).all()
        counts["n_total"] = len(rows)

        bulk_updates: list[tuple[int, str | None]] = []
        for row_id, level, team, current_org in rows:
            if current_org:
                counts["n_already_set"] += 1
                continue
            if not team:
                counts["n_unmapped"] += 1
                continue
            new_org: str | None = None
            if level == "MLB":
                new_org = team
                counts["n_mlb"] += 1
            else:
                mapped = parent_map.get(team)
                if mapped:
                    new_org = mapped
                    counts["n_minor_mapped"] += 1
                else:
                    counts["n_unmapped"] += 1
                    unmapped_teams[team] += 1
            if new_org and new_org != current_org:
                bulk_updates.append((row_id, new_org))

        counts["n_changed"] = len(bulk_updates)

        if dry_run:
            logger.info("DRY RUN — %d rows would be updated", len(bulk_updates))
        else:
            # Bulk UPDATE in chunks. SQLAlchemy's executemany is
            # efficient enough for 100K-row updates; chunk to keep
            # each transaction small.
            chunk_size = 5000
            for i in range(0, len(bulk_updates), chunk_size):
                chunk = bulk_updates[i:i + chunk_size]
                session.execute(
                    update(Season),
                    [{"id": rid, "org": org} for rid, org in chunk],
                )
                session.commit()
                logger.info("  committed chunk %d / %d (%d rows)",
                            i // chunk_size + 1,
                            (len(bulk_updates) + chunk_size - 1) // chunk_size,
                            len(chunk))
    except SQLAlchemyError:
        session.rollback()
        raise
    finally:
        session.close()

    # Top unmapped teams
    if unmapped_teams:
        top = sorted(unmapped_teams.items(), key=lambda kv: -kv[1])[:10]
        logger.info("Top 10 unmapped teams (manual review candidates):")
        for team, n in top:
            logger.info("  %s: %d rows", team, n)

    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="Compute counts but don't UPDATE.")
    args = ap.parse_args()
    counts = backfill(dry_run=args.dry_run)
    print()
    for k, v in counts.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
