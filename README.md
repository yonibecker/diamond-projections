# Diamond Projections

A baseball-prospect projection model: minor-league stats translated onto
an MLB-equivalent scale, fed into a comp-based model that predicts each
prospect's MLB outcome.

**Live app:** <https://diamond-projections.streamlit.app>

Inspired by Nick Iacoban's [Watch the Stats](https://buymeacoffee.com/watchthestats)
(NHLe in hockey). This is the analog for baseball — translate
minor-league production across levels onto the MLB scale, then
forecast each prospect's MLB outcome via a k-NN comp model + GBM
blend + Platt-calibrated probabilities.

## Walk-forward performance

Trained on drafts ≤ 2015 (10-year maturity buffer); held out on
2016-2019:

| Metric           | Hitter    | Pitcher   |
|------------------|-----------|-----------|
| P(MLBer) AUC     | **0.871** | **0.887** |
| P(Star) AUC      | 0.938     | 0.919     |
| Career WAR RMSE  | 5.99      | 3.47      |

These numbers reflect *raw comp-model output*. Calibration changes
the probabilities surfaced in the app, not the model's discrimination
— so the AUCs are honest under any post-Tier-6A calibration tweak.

## Architecture

```
Data Pipeline → MiLBe Engine → Projection Model → Output (cards, rankings, app)
```

- **Data pipeline** — MLB Stats API, Baseball Reference, FanGraphs,
  Baseball Savant. SQLite at `data/diamond.db`. Daily refresh via
  launchd cron.
- **MiLBe engine** — multipliers per (league, year) putting wOBA / FIP /
  K%–BB% on an MLB-equivalent scale. Fit jointly via a network of
  player transitions (CJ Turtoro / WTS-style). Park-neutralized,
  survivorship-balanced, age-weighted, frozen for walk-forward
  validation.
- **Comp model** — two k-NN models (hitter, pitcher) over a historical
  pool of 2005-2015 drafts. GBM blend at `comp_weight=0.4`. Per-rank
  Platt calibration keyed on `highest_level_rank` (post-Tier-6A;
  isotonic was the prior default).
- **Output** — PNG cards (matplotlib/Pillow), CSV rankings, Streamlit
  app at the URL above.

For deeper detail, see [`CLAUDE.md`](./CLAUDE.md).

## Running locally

```sh
git clone https://github.com/yonibecker/diamond-projections
cd diamond-projections

# Use the Python interpreter the project's pyproject.toml is pinned to.
python -m venv .venv
.venv/bin/pip install -e .[dev,app]

# Bootstrap the DB — pulls the latest snapshot from a GitHub release.
# Needs GITHUB_TOKEN with Contents: Read for the diamond-projections repo.
GITHUB_TOKEN=ghp_xxx PYTHONPATH=src .venv/bin/python -c \
  "from diamond_projections.db_bootstrap import ensure_db; ensure_db()"

# Streamlit app
PYTHONPATH=src .venv/bin/streamlit run app.py

# Or any CLI command (model training, ingestion, validation)
PYTHONPATH=src .venv/bin/python -m diamond_projections.cli --help
```

## API (Phase 4)

A read-only FastAPI server for the Next.js front end. It serves
[`web/API_CONTRACT.md`](web/API_CONTRACT.md) under `/v1` and reads only the
snapshot tables (`projection_snapshots`, `player_projections`,
`player_trajectory_points`, `player_comps`), using the snapshot whose
`is_current` is true.

```sh
.venv/bin/pip install -e .[api]

# No real snapshot yet? Load web/fixtures into a scratch DB (flagged is_fixture).
PYTHONPATH=src .venv/bin/python -m diamond_projections.cli load-fixture-snapshot \
  --db /tmp/dp-api.db --create-tables

PYTHONPATH=src .venv/bin/python -m diamond_projections.cli serve-api --db /tmp/dp-api.db
# -> http://127.0.0.1:8000/v1/rankings  (OpenAPI docs at /v1/docs)

# Point the UI at it
cd web && NEXT_PUBLIC_API_URL=http://localhost:8000/v1 npm run dev
```

| Env var | Default | Meaning |
|---|---|---|
| `DIAMOND_API_DB` | `data/diamond.db` | SQLite file to serve (opened read-only). `--db` overrides it. |
| `DIAMOND_API_CORS_ORIGINS` | none | Extra allowed origins, comma-separated. `http://localhost:3000` is always allowed. |

`load-fixture-snapshot` refuses to replace a current snapshot that is real
data unless you pass `--force`. Against a real DB the tables come from
`alembic upgrade head`; `--create-tables` is for scratch DBs only.

## Tests

```sh
PYTHONPATH=src .venv/bin/pytest
```

233 tests as of 2026-05-03 covering MiLBe equivalency, comp model,
calibration, ingestion (player + bonus + Statcast + international),
card rendering, app data layer.

## Deploy

The Streamlit Cloud deploy snapshots `data/diamond.db` to a GitHub
release on each `--offseason` refresh; the deployed app pulls the
latest snapshot at startup. Full walkthrough in [`DEPLOY.md`](./DEPLOY.md).

## Status (2026-05-03)

- **Tier 6** (calibrator overhaul + refresh-pipeline repair) shipped.
  Top `p_bust` plateau cluster collapsed from 3,352 → 21 prospects;
  daily refresh runs end-to-end via launchd.
- **Wave 2** historical data backfill — 32% bonus coverage on 2005-2014
  drafts; NPB / KBO / CPBL ingest in flight.
- **Tier 8** post-data model work — `signing_bonus_log` added to comp
  distance with stage-heavy weighting at Draft+0/+1.

See [`CLAUDE.md`](./CLAUDE.md) for the full audit history, roadmap,
and the calibration / MiLBe / comp-model methodology.

## Origin

Built as a personal project; the public Streamlit app is the
artifact. Architecture and audit history are documented in CLAUDE.md
so anyone (including future Claudes) can pick up where it left off.

Inspired by, but not affiliated with, Nick Iacoban's hockey-side
work at Watch the Stats.
