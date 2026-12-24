# Diamond Projections

Forward-looking value projections for every professional baseball player,
from a 17-year-old in the Dominican Summer League to a 35-year-old veteran,
on one scale. Each player gets a distribution of future fWAR built from
historical comparables, and three headline numbers come from it:

- **Rest-of-career fWAR**, with a p10–p90 range
- **Next-3-year fWAR**
- **Surplus value**: projected WAR × $8M per WAR, minus what the club still
  owes, over the seasons it controls the player

It is built for front-office-style questions: who is worth more, what a
trade does to each side, what a fair contract or extension looks like.

Inspired by Nick Iacoban's [Watch the Stats](https://buymeacoffee.com/watchthestats)
(NHLe in hockey). Not affiliated with it, MLB, FanGraphs or any club.

## What's in the app

| Page | What it does |
|---|---|
| **Rankings** | Every player, filterable by position, age, org, service time, contract and status, sortable by any metric. A detail panel shows the WAR trajectory, the closest historical comps, contract and surplus breakdown, and how the projection has moved over time. CSV export of any view. |
| **Teams** | Organization totals: projected roster WAR, surplus, farm value. Each club has a page with its projected roster, top 30 prospects, non-tender candidates, Rule 5 protection list, payroll and luxury-tax outlook, and positional needs with trade targets. |
| **Trade** | Pick two clubs and the players each sends. Shows expected value moved, the chance each side comes out ahead, and the payroll and luxury-tax effect. |
| **Free agents** | This offseason's MLB free agents with fair-contract values by length. |
| **Extensions** | For a player under club control: the club's break-even salary by contract length vs the player's expected pay without a deal. |

Everything is keyboard-friendly and the URL reproduces the view, so a filtered
ranking or a trade can be shared as a link.

## How the projections work

```
Ingest → MiLB translation (MiLBe) → prospect model ┐
                                     MLB model     ┴→ trajectory layer → snapshot → API → web
```

**Minor-league translation (MiLBe).** For every league and season, a
multiplier puts minor-league wOBA, FIP and K%–BB% on an MLB scale, fit
jointly from players who moved between levels. Park-neutralized, weighted
by age, and balanced for the fact that promotions vastly outnumber
demotions.

**Prospect model.** Stats only, with no scouting grades. The 100 most similar
historical prospects (by translated production, age for level, plate
discipline, draft position and more) supply real career paths, aligned by
years since draft. A gradient-boosted regression of career WAR sets the
level; each prospect's comp paths are scaled to it.

**MLB model.** A weighted nearest-neighbour search over every (player, season)
since 1995 with a known outcome, using rate stats, Statcast quality of
contact and pitch data, defense (OAA, then UZR), injury history and age. Each
comp's following seasons become one simulated future.

**Trajectory layer.** Each player gets 1,000 joint simulated careers
(WAR by season for 20 seasons). Early-career players blend the two models,
shifting to the MLB model as big-league playing time accumulates. Per-season
calibration curves, fit walk-forward on past cohorts, correct the level by
age and horizon. Every number on the site, including ranges and surplus,
comes from the same draws.

**Contracts and surplus.** Remaining salaries, options, opt-outs and
arbitration years come from public payroll pages. Option and tender
decisions are made on expected value. Arbitration salaries without a figure
are modeled as a share of projected value. Deferred money is valued at its
luxury-tax present value.

### Validation

Every check is walk-forward: the model is fit as of a past season and
scored on what happened afterwards.

| Check | Result |
|---|---|
| MLB hitters, next-3 fWAR RMSE (as-of 2012/16/19/22) | 3.01, vs 3.17 for a Marcel-style baseline |
| MLB pitchers, next-3 fWAR RMSE | 2.31, vs 2.49 for the baseline |
| Prospect hitters, 7-year fWAR RMSE (as-of 2012/14/16/19, each held out) | 2.21 |
| Prospect pitchers, 7-year fWAR RMSE | 1.57 |
| Chance of a 2+ WAR career, AUC (hitters / pitchers) | 0.917 / 0.882 |

Known limits: relievers are hard to rank for any model (Spearman ρ about
0.36), nothing past about 14 seasons is validated, and two-way players are
under-projected. Model notes and the full validation history are in
[`CLAUDE.md`](./CLAUDE.md) and [`docs/model-history.md`](docs/model-history.md).

## Data sources and licensing

| Source | Used for |
|---|---|
| [MLB Stats API](https://statsapi.mlb.com) | Rosters, minor-league stats, transactions, injured list |
| [FanGraphs](https://www.fangraphs.com) | MLB seasons and fWAR; RosterResource payroll pages (saved by hand) |
| [Baseball Savant](https://baseballsavant.mlb.com) | Statcast and Outs Above Average |

The code in this repository does not include any of that data. Each source
has its own terms, and the data, MLB player headshots and team logos are not
licensed for redistribution or commercial use. If you run this yourself,
pull the data under each provider's terms. The FanGraphs ingest stops when
it meets a bot challenge rather than trying to get around it.

## Getting started

Requirements: Python 3.11+, Node 20+.

```sh
python -m venv .venv
.venv/bin/pip install -e ".[dev,api]"
.venv/bin/alembic upgrade head          # creates data/diamond.db
```

**Try the website without any data.** With no API configured, it runs on
bundled fictional fixtures:

```sh
cd web && npm install && npm run dev    # http://localhost:3000
```

**Run the API.** Against a database with a snapshot (see below), or against
the fixtures:

```sh
PYTHONPATH=src .venv/bin/python -m diamond_projections.cli load-fixture-snapshot \
  --db /tmp/dp-api.db --create-tables
PYTHONPATH=src .venv/bin/python -m diamond_projections.cli serve-api --db /tmp/dp-api.db
# http://127.0.0.1:8000/v1/rankings   (OpenAPI docs at /v1/docs)

cd web && NEXT_PUBLIC_API_URL=http://localhost:8000/v1 npm run dev
```

**Build real projections.** Ingest, then fit and snapshot. A first full
ingest takes hours; it is rate-limited on purpose.

```sh
scripts/refresh.sh --offseason          # ingest, retrain, build-snapshot
```

**Back up the database.** `python scripts/backup_db.py` (also run by the daily
refresh) keeps private copies in `~/Diamond Projections backups`, or in
`DIAMOND_BACKUP_DIR` (use an external drive to survive losing the Mac).
Don't publish the full database: this repo is public and the database holds
licensed data, so `scripts/snapshot_db.py` should not be run on it.

`diamond --help` lists every command (ingest steps, `validate-mlb`,
`validate-trajectory`, `build-snapshot`, and so on).

| Env var | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `sqlite:///data/diamond.db` | Pipeline database |
| `DIAMOND_BACKUP_DIR` | `~/Diamond Projections backups` | Where `backup_db.py` writes |
| `DIAMOND_API_DB` | `data/diamond.db` | SQLite file the API serves (read-only); `--db` overrides it |
| `DIAMOND_API_CORS_ORIGINS` | none | Extra allowed origins, comma-separated |
| `NEXT_PUBLIC_API_URL` | none (fixtures) | API base URL for the website |

## API

A small read-only JSON API under `/v1`: rankings with filters and sorting,
player detail, trajectory, comps and history, teams, and free agents. The
contract, with every field documented, is
[`web/API_CONTRACT.md`](web/API_CONTRACT.md).

## Repository layout

```
src/diamond_projections/
  ingest*.py, *_ingest.py   data ingestion (MLB Stats API, FanGraphs, Savant, contracts, transactions)
  milbe.py                  minor-league translation factors
  prospect_war.py, model.py prospect comp model + WAR regressor
  mlb_features.py, mlb_model.py   MLB comp model
  trajectory.py             simulated careers, blending, calibration
  value.py                  contracts and surplus value
  snapshot.py               builds one ranking run into the snapshot tables
  validate_*.py             walk-forward validation
  api/                      FastAPI app (read-only over the snapshot tables)
web/                        Next.js site
alembic/                    database migrations
scripts/                    refresh, deploy and maintenance scripts
tests/                      pytest suite
```

## Tests

```sh
PYTHONPATH=src .venv/bin/pytest -k 'not smoke'   # ~500 tests, a few seconds
cd web && npx vitest run && npx tsc --noEmit && npx eslint src
```

The `smoke` tests build the full prospect table and take over an hour.

## Deploying

The reference deployment is two Vercel projects: the Next.js site and a
FastAPI function that ships its own read-only SQLite file holding only the
current snapshot (`scripts/build_api_db.py`). `scripts/deploy_vercel.sh`
deploys both; `--api-only` pushes new data without rebuilding the site.

## License

No license has been chosen yet, so all rights are reserved by default.
