# Diamond Projections

A projection tool for front offices. It ranks every player, from a DSL
17-year-old to a 35-year-old veteran, on one forward-looking value scale:
rest-of-career fWAR (p10/p50/p90), next-3-year fWAR, and surplus value
at $8M/WAR minus remaining salary.

Inspired by Nick Iacoban's [Watch the Stats](https://buymeacoffee.com/watchthestats)
(NHLe in hockey), but not affiliated with it.

## How it works

```
Ingest → MiLBe → prospect comp model ┐
                 MLB comp model      ┴→ trajectory layer → snapshot → FastAPI → Next.js
```

- **Ingest:** MLB Stats API, FanGraphs, Baseball Savant and RosterResource
  contracts, into SQLite at `data/diamond.db`.
- **MiLBe:** per-(league, year) multipliers that put minor-league wOBA,
  FIP and K%–BB% on an MLB scale.
- **Prospect model (frozen):** kNN comps, a GBM blend and Platt
  calibration.
- **MLB comp model:** kNN over 1995+ (player, season) rows with known
  rest-of-career outcomes.
- **Trajectory layer** (`trajectory.py`): 1,000 joint WAR-by-season draws
  per player. It routes each player to one model or blends the two. Every
  metric and band comes from those same draws.
- **Snapshot** (`diamond build-snapshot`): one complete ranking run in the
  `projection_snapshots` tables. The API serves only these.

Validation numbers, model details and known gaps are in
[`CLAUDE.md`](./CLAUDE.md) and on the site's Methodology page.

## Running locally

```sh
python -m venv .venv
.venv/bin/pip install -e .[dev,api]

# Bootstrap the DB from the latest GitHub release snapshot.
# Needs a GITHUB_TOKEN with Contents: Read on this repo.
GITHUB_TOKEN=... PYTHONPATH=src .venv/bin/python -c \
  "from diamond_projections.db_bootstrap import ensure_db; ensure_db()"

# API, from data/diamond.db (read-only)
PYTHONPATH=src .venv/bin/python -m diamond_projections.cli serve-api
# -> http://127.0.0.1:8000/v1/rankings  (OpenAPI docs at /v1/docs)

# Website
cd web && npm install && NEXT_PUBLIC_API_URL=http://localhost:8000/v1 npm run dev
```

The website needs no API to try: without `NEXT_PUBLIC_API_URL` it runs on
bundled fixture data. To get an API without the real DB, use
`load-fixture-snapshot --db /tmp/dp-api.db --create-tables` and then
`serve-api --db /tmp/dp-api.db`.

| Env var | Default | Meaning |
|---|---|---|
| `DIAMOND_API_DB` | `data/diamond.db` | SQLite file to serve (opened read-only). `--db` overrides it. |
| `DIAMOND_API_CORS_ORIGINS` | none | Extra allowed origins, comma-separated. `http://localhost:3000` is always allowed. |

The API contract is [`web/API_CONTRACT.md`](web/API_CONTRACT.md).

## Refreshing data

```sh
scripts/refresh.sh            # daily: current-season ingest + factors + snapshot
scripts/refresh.sh --offseason  # also relabels outcomes, retrains, rebuilds
```

After a refresh, `python scripts/snapshot_db.py` publishes the DB as a
`db-YYYY-MM-DD` GitHub release, which `db_bootstrap` downloads.

## Deploy (Vercel, internal use)

| | URL |
|---|---|
| Site | <https://diamond-projections.vercel.app> |
| API | <https://diamond-projections-api.vercel.app/v1> |

```sh
npx vercel@65.8.0 login              # once
scripts/deploy_vercel.sh             # API with a fresh snapshot, then the site
scripts/deploy_vercel.sh --api-only  # data only (what refresh.sh runs)
```

The API is a Vercel FastAPI function that ships its own read-only SQLite
file holding only the current snapshot (`scripts/build_api_db.py`,
~58 MB). Live data changes only when the script runs; `refresh.sh` runs
it with `--api-only` after each `build-snapshot`. Redeploy the site only
when `web/` changes. The URLs are public but unlisted. The MLB headshots
and logos and the FanGraphs contract data are fine for internal use but
are not licensed for a public or commercial site.

## Tests

```sh
PYTHONPATH=src .venv/bin/pytest -k 'not smoke'   # fast suite, a few seconds
cd web && npx vitest run && npx tsc --noEmit
```

The `smoke` tests build the full prospect table and take over an hour.
