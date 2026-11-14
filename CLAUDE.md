# CLAUDE.md — Diamond Projections: Baseball Prospect Projection Model

## Project Overview

Inspired by Nick Iacoban's [Watch the Stats](https://buymeacoffee.com/watchthestats)
(NHLe in hockey). We do the analog for baseball — translate minor-league
production across levels onto an MLB-equivalent scale, then forecast each
prospect's MLB outcome via a comp model. Scope today: the snapshot
pipeline, the FastAPI backend and the Next.js site (`web/`). The
Streamlit app, PNG cards and CSV/PDF outputs were removed 2026-11-12.

Philosophy: transparent, data-driven projections with enough underlying
detail (comp lists, percentile bands) that the reader can draw their own
conclusions. Headline P(MLBer) is a summary; the comp list is the model's
actual output. **Superseded by the 2026-11-12 direction below.**

---

## Direction (2026-11-12): front-office rebuild

**Philosophy.** Diamond Projections is a tool for front offices. It
ranks *every* player, from a DSL 17-year-old to a 35-year-old veteran,
on one forward-looking value scale. The front end is sleek, dense, and
quick to browse. Comps and p10/p90 bands stay first-class, because
front offices already think in comps.

**Scope.** Keep only **Rankings** (with filters for position, age, org,
service time, contract, and status) and **Methodology**. Drop Welcome,
Top 100, Organizations, and Draft. The approved visual mock is
dark, dense, uses tabular numerics, has a right-hand player detail
panel (trajectory + top comps), and is keyboard-first:
https://claude.ai/artifact/52RYraw4YrpYcUb7NMd9CU

**Ranking metrics.** There are three, all derived from one per-player
forward WAR trajectory distribution:
1. Rest-of-career fWAR, as p10/p50/p90.
2. Next-3-year fWAR.
3. Surplus value ($M) = Σ projected WAR × flat **$8M/WAR**, minus
   remaining guaranteed salary. This needs a new contract ingest.

**Ranked by the mean (since 2026-11-13).** Every `Band` carries `mean`
(the expected value of the draws) next to p10/p50/p90, and the mean is
the headline number, the rank and the API sort key.
- **Why.** For a bust-or-star prospect the median sits near the bust
  outcome. Under the stats-only prospect model, Arias's RoC p50 is 9.6
  while his comps average 16.5 career WAR. The walk-forward checks
  calibrate means, not medians.
- **Storage.** `roc_mean`, `war3_mean` and `surplus_mean` columns, plus
  `player_trajectory_points.mean`, added by Alembic `c5d8e2a4f6b1`. They
  are null in older snapshots.
- **API.** `RESPONSE_REVISION` is 3, and the chart line is the per-season
  mean.

**Model: unified comp paradigm, split feature pipelines.**
- The prospect model was **rebuilt 2026-11-13** as a stats-only WAR model:
  similarity-weighted comps plus a WAR regressor, with no tiers and no
  scouting grades (see "Stats-only prospect WAR model" under Phase 2). The
  tier pipeline described under Phase 3 below (comp → GBM → Platt → FV
  prior) no longer drives any number on the site. It still exists for
  `prebuild-prospects` and its validation history.
- A new **MLB comp model** uses kNN over historical `(player, age,
  season)` rows with known rest-of-career outcomes. Features: wRC+,
  FIP-, Statcast, defense, injury, position, age. Pool: **1995+**
  debuts. The pool is NOT restricted to the Statcast era, because that
  would gut the depth of elite and old-age comps.
- **OAA (Savant, 2016+)** is a bilaterally-gated feature, the same
  pattern as the existing Statcast bonus. DRS/UZR (2002+) is the
  pre-2016 defensive fallback. The catcher framing gap remains.
- Early-career MLBers get a blend of both models, with the weight
  shifting to the MLB model as MLB PA/IP grows.
- The Draft+N cap no longer limits who can be ranked.

**Stack.** Next.js front end + thin FastAPI backend over the same
SQLite snapshot. The Streamlit app does not need to run in parallel
during the rebuild, since this is the offseason.

**Phases.**
1. MLB comp model: pool construction, feature ingest, and walk-forward
   validation against actual rest-of-career WAR.
2. Unified trajectory layer (routing + blend, one output schema).
3. Contract ingest + surplus value.
4. FastAPI backend.
5. Next.js front end (Rankings + Methodology).
6. Deploy (Vercel UI + hosted API, keeping the GH-release DB snapshot).
   **Done 2026-11-13**, for internal use with no login:
   - Site: <https://diamond-projections.vercel.app>.
   - API: <https://diamond-projections-api.vercel.app/v1>, a Vercel
     FastAPI function (`deploy/vercel-api/index.py`) that bundles a
     current-snapshot-only SQLite file (`scripts/build_api_db.py`,
     ~58 MB).
   - `scripts/deploy_vercel.sh` deploys both. `refresh.sh` runs it with
     `--api-only` after `build-snapshot`; it is a no-op without a Vercel
     login. Both projects are on the yonibecker Hobby team, deployed from
     this Mac, not from git.
   - Gotchas:
     - The FastAPI preset needs `app` in a root `index.py`. A
       `vercel.json` rewrite to `api/index.py` 404'd every route.
     - The production alias lags a deploy by a few seconds, so the script
       polls `/v1/meta`.
     - The first site build failed once on a transient Google Fonts fetch
       in `next/font`; a retry passed.
     - `vercel link` writes `web/.env.local` with an OIDC token. Delete
       it; nothing here needs it.

**Phase 2 → Phase 4 handoff: snapshot tables** (`models.py`, Alembic
`b7e2d4c6a8f1`). Phase 2 writes one complete ranking run per
`projection_snapshots` row, with exactly one `is_current=True`, into
`player_projections`, `player_trajectory_points` and `player_comps`.
The API reads only these tables and serves `web/API_CONTRACT.md`.
- **Filter/sort columns** are denormalized on `player_projections`.
- **`detail_json`** is the full `PlayerDetail` body, served as-is.
- **Ranks** are over the full population, and the `rank_delta_*`
  columns hold the change vs the previous snapshot.
- **`player_key`** is the contract's stable opaque id:
  `m<mlbam_id>` when the player has an MLBAM id, else `p<players.id>`.

### Phase 4: FastAPI backend (built 2026-11-12)

`src/diamond_projections/api/` (`diamond serve-api`) serves
`web/API_CONTRACT.md` under `/v1`. It reads only the four snapshot
tables, through a SQLite `mode=ro` engine, for the `is_current`
snapshot. Run instructions and env vars are in the README "API" section.
- **What Phase 2 must write.** For the server to work unchanged:
  - `name_search = api.labels.fold(name)`.
  - `detail_json` is the full `PlayerDetail`; rankings rows are cut from it.
  - `meta_json` holds `pool`, `validation`, `war_dollar_rate_m` and
    optionally `is_fixture`. The server fills in `model_version`,
    `as_of_date` and `generated_at` from the snapshot columns, and computes
    `population` from the rows.
  - A comp's `rank` is 1 for the most similar.
- **Derived, not stored.** For `blend` players the comps `model_source`
  is `mlb` if `mlb_model_weight >= 0.5`, else `prospect` (the contract's
  tie rule).
- **Fixture snapshot.** `diamond load-fixture-snapshot` writes
  `web/fixtures` with `is_fixture: true`. It copies the single fixture
  `rank_delta` into all three `rank_delta_*` columns.
- **Tests.** `tests/test_api_contract.py` runs on a temp DB. Parity is
  checked against golden output from the real `fixture-api.ts`
  (`web/scripts/api-parity-golden.ts`, which writes
  `tests/fixtures/api_parity_golden.json`); rerun it when the fixtures
  change.
- **Strictness.** `org` values are not validated (an unknown org matches
  nothing). Every other enum returns 422.
- **Images and data dates** (added 2026-11-12):
  - `headshot_url` and `org_logo_url` are derived in the API, not stored.
    Headshots are MLB "spots" (square and pre-circled; the 2:3 portrait
    cropped badly). Logos come from `mlbstatic.com/team-logos/<team_id>.svg`.
    MLB owns these images: fine for internal use, but license them before
    a commercial public deploy.
  - Org abbreviations: the snapshot emits MLB-style codes (KC, TB, SD, SF,
    WSH, CWS). `labels.py` / `labels.ts` carry both these and the FG-style
    codes.
  - `/meta.data_updated_at` and `data_sources`: the newest row timestamp
    per source, written into `meta_json` by `build-snapshot`
    (`snapshot.data_freshness`). It moves only when an ingest changes
    rows. The UI shows it as "Data updated <day>" in the top bar.
- **Caching.** `Cache-Control: public, no-cache`, with an ETag over
  `RESPONSE_REVISION` + snapshot id + `generated_at` + model version +
  as-of date. The old `max-age=300` plus a model-version/date ETag let
  browsers serve a superseded snapshot. Bump `RESPONSE_REVISION` whenever
  a response's shape changes.
- **Statcast refresh.** `ingest-statcast --refresh` re-downloads the
  cached Savant CSVs. Without it, a season stays frozen at its first
  fetch; until 2026-11-12, 2026 sat at May (batting) and Aug (pitching).
  `refresh.sh` passes `--refresh` for the current season.

### Phase 3: contracts + surplus value (built 2026-11-12)

**Source: FanGraphs RosterResource payroll pages**
(`/roster-resource/payroll/<team>`), parsed from `__NEXT_DATA__`. It is
the only free source with MLBAM ids, per-season status (guaranteed,
ARB n, pre-arb, club/player/mutual/vesting option, opt-out, FA),
option buyouts, service time, and FG arb-salary projections. robots.txt
allows it. The FG ToS asks for access "through the interface"; that's
fine for internal use, but a commercial public deploy should license
the data. Rejected sources:
- Spotrac: robots.txt disallows ClaudeBot and anthropic-ai.
- Cot's: Anubis bot wall, free text, no ids.
- Baseball Reference: its data-use policy bars tools built on scraped
  data.
- MLB Stats API: no salary data.

**Pieces.**
- `contracts` table: one row per (mlb_id, season, fg_contract_id),
  added by Alembic `a3c1e7f2b9d4`.
- `contract_ingest.py` + `diamond ingest-contracts [--team] [--from-dir]`.
- A step in `refresh.sh --offseason` (non-fatal).
- `value.surplus_value()`, a pure function: WAR by season (point or
  joint samples) + `ContractYear` rows → surplus $M (point,
  p10/p50/p90, per-season breakdown) at `DOLLARS_PER_WAR = $8M`.
  The rules for options, non-tenders, opt-outs, and modeled arb
  salaries are in the block comment in `value.py`.
- Only controlled seasons count. FA seasons are assumed to be priced
  at market, so their surplus is 0.
- The legacy prospect calculator `value_projection` ($10M/WAR, behind
  `diamond value`) is untouched in the same module.

**Coverage: 30 of 30 teams (2026-11-12), from browser-saved pages.**
FanGraphs is behind Cloudflare. After the first few scripted requests
on 2026-11-12, every page returned an interactive challenge, including
the prospect board `amateur_ingest` uses. The ingest recognizes the
challenge, stops, and reports the blocked teams; it does not try to
bypass it. Polite retries at 18:22, 18:35 and 18:57 PT were all
challenged.

The user then saved all 30 payroll pages from their own browser, and
they were ingested with `--from-dir`:
- 680 players and 3,480 contract-season rows (2025-2035).
- 680/680 players (100%) matched to `players.mlb_id`.
- 0 rows skipped.
- 2027+ status mix:
  - 1,350 arb seasons. 269 have an FG salary projection; the rest are
    left for WAR-share modeling.
  - 603 free-agent markers.
  - 560 guaranteed.
  - 360 pre-arb, at modeled league minimum.
  - 78 club options, 20 opt-outs, 15 player options, 11 mutual
    options, 10 vesting options.

**How to save pages for a refresh:**
- Open `view-source:https://www.fangraphs.com/roster-resource/payroll/<slug>`,
  then Cmd+S as `<slug>.html`. `--from-dir` unwraps Chrome's
  view-source format.
- Don't click from one RosterResource page to another and then save.
  FG navigates client-side, so the embedded `__NEXT_DATA__` stays the
  first page's (e.g. a depth chart) and has no contracts.
- Seven 2027 label variants are mapped in `_TYPE_MAP`. `NOT 40 MAN`
  (5 rows, e.g. outrighted or restricted-list players still owed
  money) is treated as guaranteed; `raw_type` keeps the label.

Every row carries `source` and `as_of`, so a later mixed-source fill
stays traceable.

**Alternative-source survey (2026-11-12): nothing usable for free.**
- MLB Trade Rumors contract tracker: subscriber-only, and has no
  per-season salaries.
- The Baseball Cube: a paid dump; its FAQ forbids using the whole DB
  to support a site.
- USA Today salary DB: robots.txt blocks Claude and anthropic-ai.
- Wikipedia: no structured payroll; season pages only mention
  contracts in prose.
- MLB StatsAPI transactions: no dollar figures ("signed free agent
  LF Cody Bellinger").
- Sportradar: has a salary field, but it's a licensed paid API.
- Lahman / Chadwick: salaries end in 2016.
- Kaggle/GitHub CSVs: no clear license, mostly re-scraped Spotrac.

Licensed options if this matters: Sportradar, a Baseball Cube
extract, or a FanGraphs data agreement.

**Known gaps.**
- A payroll page lists only players the club controls (~20-30 per
  team in the offseason). Minor leaguers off the 40-man roster and
  unsigned free agents have no rows. The valuation models them with
  `default_control_schedule` (pre-arb → arb → FA from the given
  service time and start season).
- Super Two status is not inferred for modeled players.
- The league minimum after 2026 carries forward the 2026 value
  ($780k), because the CBA expires Dec 2026.
- Not modeled: incentives, deferred-money present value, cash owed
  from other clubs (`dataOtherPayments`), luxury-tax AAV, and the
  qualifying offer.
- A run of opt-out seasons is treated as one walk-or-stay decision at
  its first season.
- Arb salaries without a figure use 25/40/60/70% of projected value
  (arb 1/2/3/4), not a raise from the prior salary.

### Phase 2: trajectory layer + snapshot writer (built 2026-11-12)

**Pieces.**
- `trajectory.py`: per-player joint draws `S[draw, season]` (1,000
  draws × 20 seasons from 2027) plus a matching `played` matrix. RoC,
  next-3, per-season bands, `p_active` and surplus are all computed from
  the same draws. No quantiles are summed.
- `validate_trajectory.py` + `diamond validate-trajectory [--cache-dir]`:
  the walk-forward scale check and ramp sweep. It writes
  `data/validation/trajectory_walk_forward.md` and
  `trajectory_corrections.json` (correction factors, ramp, Methodology
  entries). It takes about 1 h cold; with a cache dir, re-running the
  analysis takes seconds.
- `snapshot.py` + `diamond build-snapshot [--as-of --draws --limit
  --keep]`: population → routing → corrections → surplus → one
  transaction that inserts the snapshot and flips `is_current`. It keeps
  the last 2 snapshots (each is ~55 MB in the DB, mostly 394k comp rows;
  the gzipped DB went from ~24 MB to ~49 MB). It is a non-fatal step in `refresh.sh
  --offseason`, after `prebuild-prospects`.
- Small additive hooks in Phase 1/3 code:
  - `MLBCompModel.project` also returns `played_samples`.
  - `build_mlb_pool(min_anchor_vol=)` builds query rows for low-volume
    players.
  - `SurplusResult.samples_m` holds per-draw totals.

**Population** (main DB, as-of 2026-11-12): **13,124 players**.
- By status: 11,793 prospect, 1,093 mlb, 238 vet.
- By model source: 11,299 prospect, 1,651 mlb, 174 blend.
- Inputs: the prospect table (11,926 players) ∪ every player with an FG
  MLB season in 2025-26 ∪ every player with a `contracts` row.
- 104 are excluded as *presumed retired*: last MLB season 2025, no 2026
  MLB or MiLB line, and no contract season ≥ 2027. There is no
  retirement feed, so this is a proxy.
- Players whose prospect-table side differs from their dominant MLB side
  stay prospect-routed. They are counted in `meta_json`.

**Stats-only prospect WAR model (2026-11-13; replaced the tier pipeline).**
- **Why.** The tier pipeline predicted tier probabilities (comp → GBM →
  Platt → FV prior), then reweighted ~30 comps so their tier mix matched.
  No step was tuned for WAR, and forcing the tier mix squashed the top
  of the board (the top 5% under-projected about 2× before correction).
- **Model** (`prospect_war.ProspectWARModel`, `trajectory.comp_draws`):
  - **Comps.** `CompModel` with every scouting grade
    (`SCOUTING_FEATURES`: FV, Pipeline FV, tool grades) at zero distance
    weight. Draft round/pick and signing bonus stay. The 100 nearest
    comps' paths are weighted by similarity² only.
  - **WAR regressor.** A `HistGradientBoostingRegressor` of career fWAR
    (floored at −5) on the same stats features (no grades) plus
    `dev_stage_rank`.
  - **Level.** The draws are tilted (`Corrections.apply_prospect`) so
    their 7-yr mean hits a linear stack: intercept + comp × the comps'
    7-yr mean + gbm × the regressor's prediction. The stack is fit in
    `validate_trajectory`; production pools all four cohorts.
    - Hitters: −0.14 + 0.91·comp + 0.19·gbm.
    - Pitchers: −0.07 + 0.44·comp + 0.31·gbm.
  - **Production pool.** Drafts 1995 … newest − 10, fit at snapshot time
    in seconds. The pickled comp model (drafts 2005-2016) is not used.
  - **Tilt floor** (`PROSPECT_MIN_ESS_SHARE` = 5%). The tilt keeps an
    effective sample of at least 50 of 1,000 draws. Without it, a
    prospect whose comps almost never reached MLB (1-3% with any WAR) had
    a level target above every draw's 7-yr sum, and all draws collapsed
    onto one outlier comp: Anderson Rivera (DSL) showed p10 = p50 = p90 =
    19.3 RoC. With the floor, hitter 7-yr RMSE went 2.23 → 2.22.
  - **Medians drop for top prospects.** Each draw is a real comp career,
    and for most prospects more than half of those are near-zero, so the
    RoC p50 the site ranks by sits low even when the mean is high.
    Example: Arias's comps average 16.5 career WAR, but his RoC p50 is
    9.6. That is the median-vs-mean issue, not a level bias: the 7-yr
    means are calibrated (top 5% projected 6.90 vs 6.63 realized).
- **Walk-forward.** As-of 2012/2014/2016/2019, each year scored with the
  stack fit on the other three, on the same holdout rows as the tier
  pipeline. Tier pipeline → stats-only:
  - Hitters 7-yr RMSE: 2.43 → 2.24.
  - Pitchers 7-yr RMSE: 1.73 → 1.58.
  - Hitters next-3 RMSE: 1.11 → 1.02.
  - Pitchers next-3 RMSE: 0.82 → 0.75.
  - Top 1% by projection, realized 7-yr: hitters 12.0 → 14.9, pitchers
    8.1 → 10.4.
  - Top 5% by projection, realized 7-yr: hitters 6.29 → 6.65, pitchers
    4.04 → 4.29.
  - 7-yr RMSE is lower in all four years for both types. Exception:
    2019 hitters, where FV helped slightly (2.27 vs 2.23 with grades).
  - Dropping the grades cost nothing overall: with FV the RMSE was
    2.23 / 1.58.
  - Comps-only (no regressor) gets most of the gain: 2.27 / 1.67.
  - Spearman ρ looks low (about 0.12-0.15) because most prospects end
    at 0 WAR.
- **Gray zone.** Prospect-only next-3 RMSE on call-ups went from 3.83 to
  3.49 (hitters). The ramp re-swept to hitters 0 → 50 PA (was 25);
  pitchers stay 0 → 20 IP.
- **What's gone from the site.** Tier probabilities, P(MLBer)/P(Star) and
  the FV prior no longer feed any number. `corrections.prospect` is now
  `{method: war_stack, intercept, comp, gbm}`; `from_json` refuses the
  old curve.

**Prospect per-season paths** (`trajectory.comp_draws`).
- Comp weights = similarity² (before 2026-11-13: rescaled per tier to the
  calibrated tier probabilities, with a 40-row tier library for tiers
  with no comp).
- Each comp's path is its realized same-side fWAR, **aligned by years
  since draft**. The stage `year` can't be used: a `Draft+5+` row
  aggregates every season from draft+5 to the end of the comp's career,
  so its `year` is his last season. Aligning on it gave all-zero paths.
- Never-MLB comps are a known 0. Comps whose last MLB season was ≥3
  seasons before the cutoff are retired, so their tails are a known 0.
- Active comps' tails are hot-decked from comps with the same MLB
  activity over the prior two offsets.

**Scale check: the main risk, and what it found.** All checks are
walk-forward. 2020 is prorated to 162 games, since projections assume
full seasons and the 60-game season otherwise reads as a ~65% WAR drop
at whichever offset hits 2020.
- **Raw prospect paths are compressed.** The bottom 80% over-project
  and the top under-project by about 2×. Top 5% projected 7-yr fWAR:
  - as-of 2016 hitters: 3.0 vs 6.5 realized; pitchers 2.2 vs 3.8.
  - as-of 2019 hitters: 4.1 vs 6.5; pitchers 1.8 vs 4.3.
  - A global factor can't fix that shape.
- **Fix: a calibration tilt** (tier pipeline; superseded 2026-11-13 by the WAR stack above).
  - An isotonic curve maps projected → realized 7-yr fWAR. Past the top
    knot it adds a constant shift; a proportional tail over-shot the
    2019 top 1% by ~50%.
  - Each prospect's own draws are exponentially tilted so their 7-yr
    mean hits the curve, then resampled. Every draw is still a real comp
    path, so the p90s don't get inflated.
  - Out of sample (fit 2016 → check 2019), top 5% after the tilt:
    hitters 8.1 projected vs 6.5 realized (**over** by 25%), pitchers
    3.1 vs 4.3 (**under** by 26%).
  - All-prospect 7-yr RMSE: hitters 2.34 → 2.31, pitchers 1.69 → 1.61.
  - Production uses the curve refit on both years pooled. The
    correction is unstable across cohorts (pool censoring differs by
    as-of), so treat prospect WAR as about ±25% at the top.
- **The MLB model over-projects aging players.** By age at anchor,
  realized / projected:
  - ≤26 is about right (0.95-1.08 for y1-6).
  - 27-29: 0.67-0.83 in y2-3 and 0.19 in y7-10.
  - 30-33: 0.58-0.82 in y1-3 and 0.29 in y4-6.
  - 34+: 0.30-0.42 in y1-3.
  - The same direction shows up at as-of 2012 and 2016.
- **The over-projection is concentrated in low-projection players.**
  Top-quartile 27-29 hitters realize 0.67× (2012) and 0.90× (2016) of
  projection; bottom quartiles realize ~0.3×.
  - A first version used flat per-(age × offset) factors. It crushed
    stars' tails (Soto RoC p50 14.8 at 28, Judge 5.8), so it was
    replaced.
- **Superseded 2026-11-13: per-season MLB correction** (see the next
  item for the original tilt it replaced).
  - **Why.** The 10-yr tilt reweights whole draws by their 10-yr sum. A
    draw with a big tail usually has a big next season too, so cutting
    the tail also cut the near term, where the raw model was already
    unbiased. On regulars at as-of 2014/17/21/23/24, raw y1 is unbiased
    at every age bucket except 34+ hitters. The tilt made it −0.18
    (hitters 30-33, y1) and −0.47 (hitters 30-33, next-3).
  - **Symptom.** Only 14% of 2026 regulars were projected to beat their
    2026 WAR in 2027. History says 38% beat it, which a median projection
    should undershoot, but not by that much.
  - **Fix.** One isotonic curve per (age bucket × forward-season group:
    +1, +2, +3, +4-5, +6-7, +8-10, +11-20), from projected mean WAR that
    season to realized (`T.MLB_OFFSET_GROUPS`, `T.rescale_season`):
    - Each season's draws are scaled so their mean hits the curve:
      multiplicatively, or as an additive shift on played draws when the
      mean is ≤0.05 or the target is negative.
    - `p_active` is unchanged.
    - The curves are fit on 10 MLB cohorts (as-of 2010-2024), each using
      every season it observes, so near-term curves have about 10× the
      data.
  - **Scoring.** Each as-of year is scored with curves fit on years ≥3
    seasons away (`MLB_HOLDOUT_GAP`). Mean over 2010-2023, current
    tilt → per-season (raw in brackets):
    - Hitters next-3: RMSE 3.119 → 3.099 [3.104], bias −0.29 → −0.00
      [+0.16].
    - Hitters 10-yr window: RMSE 6.100 → 6.076 [6.132], bias −0.21 →
      +0.01 [+0.75], ρ 0.597 → 0.603.
    - Hitters top 10% by projection, 10-yr bias: −1.15 → −0.92.
    - Pitchers next-3: RMSE 2.367 → 2.365 [2.350], bias −0.05 → −0.01
      [+0.09]. All three versions are within noise for pitchers; raw
      ranks marginally best.
    - Top 2% young hitters, next-3: per-season 13.40 vs 13.43 realized
      (raw 14.03), so the small cut to elite young stars is calibration.
      Unlike the rejected flat factors, the curves are level-dependent.
    - Next-3 p10/p90 coverage (as-of 2016/19/21): 11.0% / 11.7% below /
      above for hitters (tilt: 7.9% / 12.7%).
  - **Snapshot effect** (snapshot 10 vs 9):
    - Regulars projected to beat their 2026 WAR: 14% → 18%.
    - Hitters 30-33, next-3: 1.66 → 2.37 (Arozarena 3.1 → 4.8, Bregman
      4.7 → 6.6).
    - Young stars dip slightly (Witt 15.7 → 14.4, Crow-Armstrong
      16.1 → 14.6).
    - Prospect-routed players are unchanged.
  - **Ramp.** Unchanged (0→25 PA, 0→20 IP). Early-career MLB-only next-3
    goes from 2.42 to 2.70 vs 2.52 realized for hitters (RMSE 3.12 →
    3.11), and from 1.42 to 1.38 vs 1.31 for pitchers.
  - **Prospects keep the 7-yr tilt.** Per-season curves tied on RMSE
    but under-projected the top 1% (hitters 7-yr −2.4 vs −0.9), and
    prospects' near term wasn't biased.
  - **Known: `p_active` runs high.** Season-3 MLB `p_active` is 0.68
    projected vs 0.63 realized (hitters), and the correction doesn't
    touch it.
  - `Corrections.from_json` refuses tilt-format MLB curves.
- **Fix (2026-11-12, superseded above): the same tilt as prospects.** One isotonic 10-yr curve per age
  bucket (originally ≤26 / 27-29 / 30-33 / 34+; now ≤29 / 30-33 / 34+,
  see below) is applied to each player's MLB
  draws. Fit on as-of 2012, checked on 2016:
  - Hitters: next-3 RMSE 3.09 → 3.02 (bias +0.24 → −0.24); 10-yr RMSE
    7.53 → 7.34 (bias +0.80 → −0.29).
  - Pitchers: bias fixed (10-yr +0.42 → −0.02), but RMSE is slightly
    worse (next-3 2.35 → 2.39, 10-yr 5.36 → 5.45). Kept for scale
    consistency; it costs pitcher accuracy.
  - Production curves are pooled over 2012 + 2016. That replaces Phase
    1's "+0.7-1.5 over-projection" caveat: the bias is an aging plus
    projection-level effect, now corrected on average.
  - Still weak: 34+ (n≈40-70 per year) and anything past 10 seasons,
    which no cohort observes.
- **Buckets merged to ≤29 / 30-33 / 34+ (2026-11-12 vet fix).** The
  separate ≤26 and 27-29 curves caused a cliff at 27: the same raw 10-yr
  projection of 30 came out as 35 at age 26 and 24 at age 27, which
  pulled down prime-age stars (Soto, at age 27, was cut from a raw 20 to
  15).
  - On the two-way cross-check (fit 2012 → check 2016, and fit 2016 →
    check 2012), neither ≤29 curve beat the uncorrected model; they
    differed by noise of about 0.1 RMSE. The 30+ curves cut 10-yr RMSE
    in both directions, for both hitters and pitchers, so they stay.
  - The pooled ≤29 curve validates the same as the split one. Blend
    next-3 RMSE: hitters 3.11 → 3.12, pitchers 2.23 → 2.20.
  - `Corrections.from_json` now refuses a corrections file fit with a
    different bucket layout.
  - **Tested and rejected:** lowering the weight on last season.
    Configs tried: `war_y0` 2 → 1 or 0.5 (with `war_ym1` raised), and
    lighter y0 volume weights. Next-3/10-yr RMSE moved ±0.03 and ρ
    ±0.005. The "down-year players rebound" residual flips sign between
    cohorts.
  - Vlad Jr.'s and Soto's low numbers are mostly the data: both had down
    2026s. Proven 27-29 hitters in the 2012 and 2016 cohorts realized
    about 14-16 fWAR over the next 10 years.
- **Same scale at the seam.** On the same early-career players (both
  models, corrected), mean next-3 is:
  - hitters: prospect 2.55, MLB 2.51, realized 2.52;
  - pitchers: prospect 1.02, MLB 1.43, realized 1.31.

**Gray-zone ramp.** `mlb_model_weight = clip(career MLB vol / hi, 0, 1)`.
- Swept on holdout prospects who already had MLB time at as-of 2016 and
  2019 (n=701 hitters, 993 pitchers). Next-3 RMSE uses the corrected
  sources.
- Chosen ramp: hitters **0 → 25 PA**, pitchers **0 → 20 IP**. Once a
  prospect has *any* MLB line, the MLB model wins. (Since the 2026-11-13
  prospect rebuild, the four-cohort re-sweep picks hitters **0 → 50 PA**:
  blend 3.00 vs MLB-only 3.01 vs prospect-only 3.49.)
- **Production hitter ramp: 0 → 150 PA, set by judgment (2026-11-13).**
  Set in `validate_trajectory.RAMP_OVERRIDE`.
  - Ramps ending anywhere from 50 to 300 PA tie within noise. Pooled
    next-3 RMSE: 50 PA 2.999; 100, 150 and 300 PA each 3.000.
  - The per-year winner moves around: 100 PA (2012), 100 (2014), about
    300 (2016), 25 (2019).
  - A 300× bootstrap picks 50 PA 34% of the time, 300 PA 31% and 150 PA
    13%.
  - On short call-ups (<150 PA, n=560), 50, 100 and 150 PA tie (2.072,
    2.074, 2.074).
  - 150 PA trusts the minor-league record longer at no measurable cost.
    De Paula (42 PA) goes from 84% MLB to 28% MLB.
  - Pitchers keep the sweep's choice, 0 → 20 IP.
- Next-3 RMSE, blend vs prospect-only vs MLB-only:

  | | blend | prospect-only | MLB-only |
  |---|---|---|---|
  | hitters, 2016 | **3.08** | 4.15 | 3.11 |
  | hitters, 2019 | **3.13** | 3.48 | 3.13 |
  | pitchers, 2016 | **2.19** | 2.43 | 2.20 |
  | pitchers, 2019 | **2.26** | 2.57 | 2.27 |

  The blend is at least as good as either model alone in both years.
- The ramp was selected on both years pooled (in-sample). Nearby ramps
  differ by a few hundredths of RMSE and the ordering flips between
  years.
- Consequence: `blend` rows are rare. The prospect model effectively
  ranks only players with no MLB time.
- **Re-checked on 7-yr outcomes for elite call-ups (2026-11-12): the fast
  ramp stays.** This was prompted by Josue De Paula. He hit .303/.401/.547
  in 588 AA PA at 21 and had a 42-PA call-up. The prospect model gives
  him RoC 12.0; the MLB model, which sees only MLB lines, gives 1.7.
  - Holdout prospects with P(MLBer) ≥ 0.5 and a short call-up (<150 PA
    hitters, <40 IP pitchers), 7-yr fWAR, 2016 and 2019 pooled, with
    corrections fit on the other cohort:
    - The prospect model over-projects (bias +2.35 hitters / +2.26
      pitchers) and ranks worse (ρ 0.21 / 0.20).
    - The MLB model is close to unbiased (−0.66 / +0.09) and ranks
      better (ρ 0.39 / 0.40).
    - A 50/50 mix beats the prospect model but loses to MLB-only.
  - Longer ramps (to 50-1000 PA) lose on 7-yr RMSE in every cohort.
  - The elite subgroup (P(MLBer) ≥ 0.7, short call-up) is n=12 hitters,
    too small to override.
  - The MLB model now sees the same-season MiLB line for hitters (the
    MiLB level shift, see "MLB comp model" below). It is a modest gain,
    not a ramp change: on this cohort it is neutral (ρ 0.39 → 0.38, RMSE
    6.81 → 6.79), so the fast ramp stays. De Paula himself barely
    moves (RoC p50 1.7 → 1.8): his 588 AA PA translate to MiLBe wOBA
    0.286, exactly the pool mean for call-ups with MiLB time, because the
    2026 Texas League factor is 0.706 (0.779 in 2025). Being 21 at AA is
    what makes the line special, and an age interaction did not validate.
  - **Learned handoff: tested and rejected (2026-11-13).** The MLB-model
    weight was fit as a logistic function of log MLB volume, age vs
    level, logit P(MLBer) and age (`scripts/check_learned_handoff.py`,
    removed with the tier pipeline; it is in commit `0896bd1`).
    Checked leave-one-cohort-out on four as-of years (2012/2014/2016/2019:
    1,552 hitters, 2,065 pitchers with MLB time), on next-3 and 7-yr fWAR.
    - Every spec lands within ±0.03 RMSE of the ramp, and the ordering
      flips between cohorts. On 7-yr pooled RMSE: hitters, ramp 6.107
      vs best learned 6.096; pitchers, ramp 3.995 vs best learned 3.990.
    - Adding age vs level and P(MLBer) does not help, and adding age
      overfits (hitter 7-yr RMSE 6.21).
    - The De Paula profile is short call-ups who are young for their
      level (≤ −1.5 yr) with P(MLBer) ≥ 0.5: n=186 hitters, 7-yr fWAR.
      Here the MLB model alone is unbiased (−0.09) with ρ 0.34. The
      prospect model alone over-projects by +2.60, with ρ 0.16. A 25%
      prospect share trims RMSE 5.80 → 5.76, but raises the bias to +0.58
      and lowers ρ to 0.31. Pitchers show the same pattern (n=278).
    - So the ramp stays. A prospect-model view far above the MLB view
      (De Paula's 21.6 vs 1.8) has historically been the over-projection,
      not hidden signal.
  - **Also shipped:** a hitter's position comes from his latest MLB
    season only if that season had ≥100 PA
    (`snapshot.latest_mlb_position`). Otherwise it falls back to the
    MiLB/roster position, so De Paula shows as CF, not DH.

**Surplus, contract and status fields.**
- **Contract players:** `surplus_value()` runs on the joint draws.
- **Minor-leaguers without a 40-man row:** draws are grouped by MLB
  debut season, and each group is valued with
  `default_control_schedule(debut)`. Never-debut draws earn and cost 0.
  `fa_eligible_season` / `horizon_through` come from the median debut.
- **Free agents:** 0.
- `contract_status` comes from the 2027 contract row. If there is none:
  prospect-routed → `minor_league`; a non-prospect whose latest season
  is MiLB → `minor_league`; else `free_agent`.
- Released minor leaguers can't be told apart from active ones (no
  transaction feed).
- **Org of a minor leaguer** (`snapshot.latest_milb_org`, fixed
  2026-11-13) comes from the latest affiliated stint:
  - Same-season stints are ordered by `updated_at`, then row id.
    `stint_order` is always 1, and a traded player's old-team row stops
    updating at the trade.
  - A missing `Season.org` falls back to the team → parent map. It is
    NaN, which is truthy, and the old `org or map[...]` never reached
    the map.
  - Effect: 444 orgs changed (e.g. Zyhir Hope LAD → DET). On a 99-player
    MLB Stats API check, 96 are right vs 40 before. Moves since the
    season ended need a current-team feed, which isn't ingested.
  - The team → parent map is the current snapshot, so a last stint
    before an affiliation change can map to the new parent (Rancho
    Cucamonga moved from the Dodgers to the Angels for 2026).
- **`model_views`** (detail field, 2026-11-13): when both models
  projected a player (a prospect with MLB time, 629 players), each
  model's own RoC / next-3 bands. The detail panel shows them next to
  the blend weight.
- Service time:
  - Comes from RosterResource when present.
  - Otherwise it is *estimated* from MLB volume (per season,
    max(PA/550, G/140) or max(IP/160, G/60, GS/30) × 172 days).
- `status`: rookie-eligible (< 130 MLB AB, < 50 IP) → `prospect`; ≥
  6.000 service → `vet`; otherwise `mlb`.
- `aav_m` is the mean of the *remaining* guaranteed seasons, not the
  deal's AAV.
- Generic `OF` maps to LF; `College` level maps to CPX (the level enum
  has no amateur value).

**Two-way players (2026-11-13).** Before this, Ohtani was projected as
a hitter only (2027 p50 4.3 after a 3.7 hitting + 2.9 pitching 2026), which
also put his surplus at −$365M.
- **Detection** (`snapshot.two_way_players`): an MLB-routed player with a
  season in the last three with ≥100 PA *and* ≥20 IP. The IP floor keeps
  out position players who throw mop-up innings. Today that is Ohtani only.
- **Projection.** He stays routed under his dominant side. The other
  side's query row comes from `build_mlb_pool(extra_mlbam_ids=)`; the fit
  pools are unchanged.
  - Each side runs through its own MLB model and per-season corrections.
  - The draws are added season by season (`combine_sides`: random
    pairing, with no correlation assumed between the sides).
  - `played` = either side played. RoC, next-3, surplus and the trajectory
    all use the sum.
- **Display.** Position is `TWP`. `detail_json.two_way_sides` holds each
  side's RoC / next-3 bands, and the detail panel shows them as Hitting /
  Pitching rows. Comps come from the dominant side only.
- **Sanity check (n=1, not a validation).** Ohtani's next-3, both sides
  vs hitting only, against realized hitting + pitching:

  | as-of | both sides | hitting only | realized |
  |---|---|---|---|
  | 2018 | 11.0 | 5.9 | 9.1 |
  | 2021 | 12.2 | 6.1 | 27.0 |
  | 2022 | 16.8 | 8.4 | 27.2 |
  | 2023 | 17.7 | 11.2 | 24.9 |

  The model still under-projects him: no comp is like him, and the per-season
  curves shrink the top.
- **Not handled: two-way prospects.** The prospect model is single-side.
  Only Josh Owens (168 PA + 20 IP at Rookie ball, 2026) is a real case,
  so he is projected as a hitter. Sean Barnett is a hitter-to-pitcher
  conversion (2026 innings only), not two-way.

**Snapshot.** Comps are top-30 by similarity, from the model with the
larger weight.
- MLB-model similarity = the unnormalized kernel `exp(-½(d/h)²)`.
- `outcome_war` = observed fWAR after the match.
- Prospect-model comps' match point is the years-since-draft-aligned
  season.
- `detail_json.rank_delta` is the RoC delta (the default sort). The API
  should swap in the active sort's `rank_delta_*` column.
- `meta_json` is `/meta` minus `generated_at`. It also has extras for
  Phase 4: `org_labels` (for `/filters`), `population_exclusions`,
  `routing_counts`, `ramp`, `corrections`.

**Runtime + sanity.**
- `diamond build-snapshot`: 8 min 44 s wall on the main DB (projection
  468 s, assembly 53 s, write 2 s).
- Rows written: 13,124 projections, 49,918 projected + 8,303 past
  trajectory points, 393,720 comps.
- The top-25 tables are in the PR description.
- The top of each table is sensible: PCA, Witt, McGonigle, Caminero, De
  La Cruz by RoC; pre-arb breakouts and top prospects by surplus; Soto,
  Vlad Jr. and Ohtani have the most negative surplus.
- Two things to know:
  - The Phase 1 MLB model reacts strongly to a down anchor season. In
    this DB, Soto's 2026 is 3.1 WAR in 482 PA, so his RoC p50 is 14
    (raw model 19).
  - Top prospects rank high after the tilt (Arias #6 RoC, p50 35). That
    is the ±25% top-end uncertainty above, and RoC past 7 seasons is not
    validated for prospects at all.

---

## MLB comp model (Phase 1, shipped 2026-11-12)

**Data.** The DB had no real per-season fWAR before this. `mlb_outcomes`
carries a home-grown WAR *proxy*, and MLB `seasons` start in 2005. New
ingest `mlb_ingest.py` (`diamond ingest-mlb-seasons`) pulls free public
data into three new tables. All three are keyed on FanGraphs `fg_id` +
MLBAM id, with no FK to `players`. Migration `a1c3e5f7b9d2`.
- `fg_batting_seasons` / `fg_pitching_seasons`, 1985-2026, from the
  FanGraphs leaderboard JSON (`type=8`, `qual=0`). Fields: fWAR, wRC+,
  wOBA, K%/BB%, ISO, BABIP, FIP/FIP-, plus the WAR run components:
  Batting, BaseRunning, Fielding, Positional, and CFraming. Pre-1995 rows
  exist only to detect pre-1995 debuts.
- `savant_oaa`, 2016-2026 (Savant CSV). It covers about 90% of 2016+
  hitter pool rows. Catchers mostly lack OAA.
- **Defensive fallback.** FG `Fielding` runs (TZ before 2002, UZR from
  2002, an OAA-era blend later). **DRS itself is not ingested.** FG's
  `stats=fld` endpoint timed out, and DRS is SIS-licensed.
- **Framing.** FG `CFraming` is about 98% populated for catchers 2008+.
  That partly closes the MLB-level catcher framing gap. Pre-2008 framing
  is missing, and the MiLB gap is unchanged.
- **Statcast gaps.** Pitcher Statcast covers only about 23% of 2015+
  pitcher rows (the existing `statcast_pitching` ingest has a 100-pitch
  floor and a `players` join). Hitter Statcast covers about 80%.
- **Injury caveat.** IL data runs 2010+ and is keyed via `players`. A
  player missing from `players` reads as 0 IL days. IL day counts jump
  in 2024+ (a parser drift in `injury_ingest`).

**Pool** (`mlb_features.build_mlb_pool`): one row per
`(player, anchor season)`, for 1995+ debuts with ≥50 PA / ≥20 IP in the
anchor season. That gives about 13.5K hitter rows and 13.4K pitcher rows.
- **Features.** Age, service years, career WAR to date, and 5/4/3-weighted
  rates (wRC+/FIP-, WAR rate, K%, BB%, ISO, BABIP, BsR, Fielding,
  positional runs, SP fraction). Also volume (2020 prorated), trajectory
  deltas, and three bilaterally-gated groups: OAA (2016+), IL history
  (2011+), and Statcast (2015+).
- **Targets.** `war_y1…war_y20`. A season with no MLB line counts as 0.
- **Censoring.** A year is observed only if it is ≤ `data_through`. A
  player is retired once he has been out of MLB ≥3 seasons, and a retired
  player's whole tail is a known 0.
- **Player type.** Set by dominant volume, so Ohtani's pitching rows are
  not in the pitcher fit pool. Since 2026-11-13 the snapshot projects him
  on both sides anyway (see "Two-way players" under Phase 2).

**Model** (`mlb_model.MLBCompModel`): standardized, weighted L2 kNN with
k=100 and a Gaussian kernel.
- **Gated groups.** A comp that lacks a gated value gets the *median*
  term, not zero. This deliberately differs from the prospect Statcast
  bonus, which favours pre-Statcast comps.
- **Output.** One sampled forward WAR-by-year path per draw. RoC
  p10/p50/p90 and next-3 are sums over those same paths.
- **Censored comps.** Their tails are filled by survivor-conditioned
  hot-deck from other neighbours.
- **Anchoring.** Played comp seasons shift by 0.8 × the Marcel-level gap
  between query and comp. Tuned on as-of 2012/2016 only.
- **MiLB level shift (hitters, added 2026-11-13).** The comp features are
  MLB-only, so a 42-PA call-up after 588 strong AA PA projected like any
  42-PA call-up. `mlb_features.load_milb_batting` adds the anchor
  season's MiLB PA and PA-weighted MiLBe wOBA (same translation as the
  prospect features). Each played forward season is shifted by
  `0.3 × milb_share_y0 × z(milbe_woba_y0)` WAR, with z over pool rows that
  had MiLB time, clipped to ±3. Full-season MLBers (share 0) are
  untouched. MiLB data starts in 2005, so earlier anchors get no shift.
  - Why a shift and not comp features: as bilaterally-gated distance
    features (share + MiLBe rate, weights 0.5-2) the MiLB line moved
    nothing. On short call-ups (<150 PA with MiLB time) ρ dropped
    slightly in the tuning years. Yet MiLBe wOBA correlates with the
    model's residual in all three cohorts (ρ +0.09 to +0.13): the
    projection was flat across MiLBe quintiles (1.7-2.3 7-yr WAR) while
    realized rose 0.85 → 2.17.
  - γ swept 0-0.6, tuned on as-of 2012+2016, 2019 held out. On short
    call-ups with MiLB time, 7-yr ρ went 0.161 → 0.172 (tuning) and
    0.249 → 0.285 (2019), with 2019 RMSE 3.42 → 3.37. Ranking keeps
    improving past 0.3, but the 2019 RMSE bottoms out at 0.3-0.45, so
    0.3 is the conservative pick. Full-season hitters move by ≤0.01.
  - **Pitchers: tested and rejected.** MiLBe FIP and K/BB, as comp
    features or as a linear residual adjustment, changed holdout ρ by
    −0.002 to +0.028 with no consistent sign.
  - Known leak: MiLBe factors are fit on transitions through 2026, not
    frozen at the as-of year. They are league-scale multipliers, not
    outcomes, so the leak is small.
  - Trajectory corrections were refit with the shift on (ramp unchanged
    at 0→25 PA; blend next-3 RMSE for early-career hitters 3.12 → 3.11).
    Snapshot impact: 280 of 13,124 players move by more than 0.05 RoC
    WAR, all MLB- or blend-routed hitters, within −0.8 to +1.2.
    Prospect-routed players and full-season MLBers do not change.

**Validation** (`validate_mlb.py`, `diamond validate-mlb`,
`data/validation/mlb_walk_forward.md`): as-of 2012/2016/2019/2022,
about 2,100 eval rows per type. The baseline is Marcel applied to fWAR,
with empirical aging; "Marcel-ext" is that baseline plus survival
weighting for careers.

| next-3 fWAR (pooled) | comp | Marcel |
|---|---|---|
| hitter RMSE / MAE / ρ | **3.01 / 2.10 / 0.593** | 3.17 / 2.32 / 0.578 |
| pitcher RMSE / MAE / ρ | **2.31 / 1.53 / 0.537** | 2.49 / 1.71 / 0.521 |
| p10-p90 coverage (target 0.80) | 0.84 hitter / 0.82 pitcher | — |

- **Next 3 years.** The comp model beats Marcel on RMSE and MAE in every
  as-of year, including the untouched 2019/2022 holdouts. It also wins
  on RMSE in every age and position stratum, except hitters ≤25, which
  is a tie (Marcel's MAE is slightly better there). Its Spearman edge is
  small (+0.01 to +0.02).
  The biggest gains are at age 30+, where Marcel's flat playing-time
  rule over-projects decliners.
- **Long horizon** (every player, all seasons through 2026, nothing
  censored). At as-of 2012 (14 seasons) the comp model wins clearly
  (ρ 0.608 vs 0.571 hitter, 0.582 vs 0.519 pitcher, with lower RMSE).
  At as-of 2016 (10 seasons) the two are roughly tied.
- **Weaknesses.**
  - The comp model over-projects long-horizon WAR by +0.7 to +1.5 over
    10-14 seasons. The hot-deck tails are a likely cause.
  - Its ρ for ages 34+ is no better than Marcel's.
  - Reliever ranking is weak for both models (ρ about 0.36).
  - The retired-only rest-of-career table favours Marcel-ext. That table
    is selection-biased (it drops players who kept producing), so treat
    it as secondary.

---

## Architecture

```
Data Pipeline → MiLBe Engine → Projection Models → Trajectory layer → Snapshot → API → web/
```

- **Data Pipeline** — scrape / API ingestion → SQLite DB at `data/diamond.db`.
  Entry: `src/diamond_projections/ingest.py`; CLI: `cli.py`.
- **MiLBe Engine** — translate stats across levels via a network of player
  transitions (CJ Turtoro / WTS-style).
- **Projection Model** — k-NN comp model + GBM blend + Platt calibration;
  outputs P(MLBer), P(Star), tier probs, projected career and peak WAR.
- **Output** — `build-snapshot` writes the `projection_snapshots` tables;
  `serve-api` serves them; `web/` (Next.js) renders Rankings + Methodology.

---

## Phase 1: Data Pipeline

**Sources.** Baseball Reference / FanGraphs (historical), MLB Stats API
for live, Baseball Savant (Statcast at MLB), FanGraphs prospect boards
(FV grades, ETAs). International (NPB / KBO / CPBL / LMB) schema exists;
ingestion scheduled (see Roadmap).

**Schema (core).**
```
players            id, mlb_id, name_full, dob, height_inches, weight_lbs,
                   bats, throws, draft_year/round/pick, signing_bonus,
                   country, primary_position, position_group
seasons            player_id, year, age, league, level, team, org,
                   position, games, stint_order, data_source
batting_stats      season_id, pa/ab/hits/2b/3b/hr/bb/k/hbp/sb/cs, avg/obp/slg/ops
pitching_stats     season_id, ip, hits/runs/er/bb/k/hr_allowed,
                   games_pitched/started, saves, era, whip
mlb_outcomes       player_id, career_pa/ip/war, peak_season_war,
                   is_mlber, is_star, first_mlb_year, last_mlb_year
scouting_grades    player_id, fg_fv (20-80), tool grades, school_type, variance
international_*    parallel schema for NPB/KBO/CPBL/LMB (currently empty)
park_factors       team_name, year, batting/pitching factors
statcast_*         batting + pitching Statcast metrics by (player_id, year)
```

**Refresh.** `scripts/refresh.sh --daily` (in-season) and `--offseason`
(full retrain). launchd plist registered as `com.diamond.refresh` (fires
daily 7:30 AM PT). Migrations: Alembic, baseline `0d2b81f7d58b_baseline.py`.

---

## Phase 2: League Equivalency Engine (MiLBe)

For every (league, year), estimate a multiplier that puts that league's
offensive (wOBA) or pitching (FIP, K%–BB%) production on the MLB scale.
Multipliers fit jointly via a network of player transitions.

**Highlights.** Park-neutralized before MiLBe. Survivorship-balanced
(promotions outnumber demotions ~32:1; demotion direction up-weighted,
capped at `DIRECTION_BALANCE_CAP=5.0`). Age-weighted via Gaussian decay
(`AGE_WEIGHT_SIGMA=4.0`). Frozen for walk-forward validation
(`as_of_year` parameter; default in `validate_model`). Two pitcher
factor sets: FIP-based and K/BB-based — both flow into pitcher comp
distance. Min sample floors: 50 PA hitters, 25 IP pitchers. Cells
without enough cross-level transitions carry
`milbe_factor_is_fallback=True` (typically all 2026 rows until ~July).

**Level hierarchy.**
```
MLB > AAA > AA > A+ > A > Rookie (FCL/ACL) > DSL
NPB ≈ AAA-to-MLB    KBO ≈ AA-to-AAA    CPBL/LMB ≈ A+/AA
NCAA D1 ≈ A-to-A+ (draft-year context only)
```

**Outputs.** `league_season_factors` (per league/year/stat_type/version),
`player_milbe_stats` (per-player translated wOBA/FIP/KBB).

**Factor drift (measured 2026-11-13; correction tested and rejected).**
A (league, year) factor keeps moving for about 4 seasons. Later seasons
add transitions out of it: a 2026 AA hitter's 2027 AAA line doesn't
exist yet. The drift always goes the same way, so recent seasons are
translated more harshly than the settled factors behind the historical
comps. That is why every 2026 level below AAA dropped about 10% at
once (e.g. Texas League batting 0.779 → 0.706).
- Measured with `scripts/measure_factor_drift.py`, which refits as of
  2022-2025 and compares with all data. Ratio = settled / factor at age
  k (k = 0 is the newest season):

  | level | batting k=0 | k=1 | k=2 | k=3 | FIP k=0 | k=1 |
  |---|---|---|---|---|---|---|
  | A | 1.10 | 1.07 | 1.04 | 1.01 | 0.78 | 0.85 |
  | A+ | 1.08 | 1.05 | 1.03 | 1.01 | 0.80 | 0.88 |
  | AA | 1.05 | 1.04 | 1.02 | 1.01 | 0.85 | 0.92 |
  | AAA | 1.02 | 1.01 | 1.01 | 1.00 | 0.95 | 0.96 |

  The newest-season ratio is stable year to year (AA batting
  1.018-1.022). A level-ratio correction cuts newest-season factor error
  vs one season later from 3.6% to 1.6% for batting and from 9.5% to
  5.8% for FIP (leave one year out).
- **The correction was rejected.** Scaling cells with k ≤ 3 by that
  table, on the honest full-pipeline walk-forward (as_of 2018), changed:

  | | drift off | drift on |
  |---|---|---|
  | hitter MLBer AUC, headline | 0.9231 | 0.9282 |
  | hitter MLBer AUC, per-stage pooled | 0.9273 | 0.9286 |
  | hitter career WAR RMSE | 3.241 | 3.288 |
  | pitcher MLBer AUC, headline | 0.9350 | 0.9319 |
  | pitcher MLBer AUC, per-stage pooled | 0.9080 | 0.9041 |
  | pitcher career WAR RMSE | 1.924 | 1.954 |

  Pitchers lost at Draft+0-2 and WAR RMSE got worse for both types. The
  frozen GBM and calibrator were fit on the drifted current-season
  inputs, so the model has partly learned around the drift. Revisit
  only together with a prospect-model refit.

---

## Phase 3: Prospect Projection Model

**Targets.**
- **P(MLBer)** — calibrated probability of 2+ career fWAR AND 500+ PA
  (or 200+ IP for pitchers).
- **P(Star)** — top ~15% career fWAR/PA rate among qualified MLBers, with
  a maturity cohort cap (only debuts ≥10 years before `through_year`
  count toward the threshold). Falls back to the full pool if the
  mature cohort < `_MIN_MATURE_COHORT` (20).
- **Continuous:** projected career fWAR, peak-season fWAR, role tier
  (Elite / All-Star / Starter / Platoon-Bench / Bust).

**Feature set (comp distance — see `model.py`).**
- MiLBe production: `milbe_woba` (hitters) or `milbe_fip` + `milbe_kbb`
  (pitchers); plus YoY trajectory deltas.
- Plate discipline: K%, BB%, ISO, BABIP, HR rate (or HR/9 for pitchers).
- Context: age vs level, highest level rank, position group flags,
  is_starter (pitchers), is_international, height/weight.
- Scouting: `fg_fv` (20-80) in distance with stage-decaying weight
  (1.8 at Draft+0 hitters → 0.5 at Draft+5+).
- Statcast bonus at MLB/AAA — bilaterally-gated (both prospect AND
  comp need values). Hitter weight 0.30; pitcher weight 0.00.

**Architecture.** Two CompModels (hitter, pitcher), k-NN over historical
pool. GBM blend at `comp_weight=0.4` (`predict_ensemble` in `ensemble.py`).
Calibration: `TierCalibrator` (`calibrate.py`), per-rank Platt scaling
(post-Tier-6A; was conditional isotonic). Two-way exclusion: Ohtani-types
(`is_two_way`: ≥200 PA AND ≥50 IP) excluded from the historical pool;
`_TWO_WAY_MIN_PA` / `_TWO_WAY_MIN_IP` mirror between `features.py` and
`outcomes.py`. Replacement level varies by era — `replacement_runs`
scales with league wOBA / FIP relative to baselines.

**Validation.** Walk-forward at ``as_of_year=2018`` with 8-year
maturity buffer, holdout drafts 2014-2018. Two regimes:

- ``validate.validate_model_e2e_honest`` runs the FULL production
  pipeline (comp → GBM → Platt → FV prior → injury) on the holdout,
  with calibrator + GBM fit on a sub-window of the temporal pool so
  no holdout labels leak. This is the headline regime — the AUCs
  users see come through this path.
- ``validate.validate_model`` measures raw comp output only.
  Monotone-invariant under any downstream calibration change, so
  useful when tuning the comp model itself (the calibrator and FV
  prior can't muddy the signal).

---

## Phase 4: Prospect Cards & Visual Output — removed 2026-11-12

The matplotlib PNG cards (`cards.py`, `images.py`, `data/fonts`,
`data/images`) and the `rankings` / `org-strength` / `compare` CSV/PNG
commands were removed with the Streamlit app. The web detail panel
replaces them.

## Technical Conventions

- Python 3.11+. Black + Ruff. Tests: pytest (`-k 'not smoke'` is the fast
  suite, ~470 cases in seconds; the smoke tests take over an hour). Web:
  vitest + `tsc --noEmit` + eslint.
- `.env` for secrets; never commit API keys.
- Run via `PYTHONPATH=src .venv/bin/python ...` or installed `diamond` CLI.
- Model artifacts versioned semver-style; the snapshot stamps the version.

---

## State of the Model (as of 2026-05-25, post per-stage audit)

The project is **pure MiLB-prospect → MLB projection**. Foreign-pro
veteran imports, two-way special-casing, and the Tier 8 observed-
outcome adjustment have all been removed. The pipeline is: comp
model → GBM blend (stage-conditional comp_weight; hitter 0.4 at
Draft+0/+1/+2 and 0.8 at Draft+3/+4/+5+, pitcher 0.4 everywhere) →
per-bucket Platt calibrator → FV prior → recent-injury post-comp
adjust (pitcher only). That's the whole model.

**Honest end-to-end walk-forward AUC** — full production pipeline
on holdout, all four artifacts (CompModel + GBM + Calibrator + FV
prior) fit inside the temporal pool. Pool drafts 1995-2010, eval
holdout drafts 2014-2018. ``as_of_year=2018``, ``lookback=5``,
``maturity=8``, ``calibrator_holdout_years=4``. Eval cohort selection
matches production (``_latest_per_player``).

Run via ``validate.validate_model_e2e_honest(player_type, as_of_
year=2018)``. Raw-comp-only baseline (``validate.validate_model``)
still available — useful when tuning the comp model itself
(monotone-invariant under any calibration change).

| metric          | hitter   | pitcher  |
|-----------------|----------|----------|
| n holdout       | 3,444    | 3,606    |
| MLBer base rate | 0.052    | 0.036    |
| Star base rate  | 0.010    | 0.004    |
| P(MLBer) AUC    | **0.923**| **0.935**|
| P(Star) AUC     | **0.986**| 0.976    |
| P(MLBer) Brier  | 0.0306   | 0.0253   |
| P(Star) Brier   | 0.0067   | 0.0034   |
| Career WAR RMSE | **2.52** | **1.71** |

The 2026-05-07 snapshot in this file previously published much
lower headline AUCs (hitter 0.724 / pitcher 0.699). Those numbers
came from a different holdout regime — `idxmax(dev_stage_rank)`-
per-player picking — that was replaced 2026-05-12 by the
production-matching `_latest_per_player` picker. AUCs on the
newer regime are much higher and were under-reported until this
update.

**The headline picker hides real early-stage difficulty.** Audit
2026-05-25 ran ``validate_model_stratified`` and a new full-pipeline
per-stage variant (``scripts/run_stratified_full_pipeline.py``) on
the same 2014-2018 holdout. The picker preferentially picks late
stages for prospects who reached them ("already made it"), which is
much easier than predicting an 18-21yo Draft+0 prospect's future.
Per-stage AUC (full production pipeline, every (player, dev_stage)
row independent):

| stage   | hitter MLBer | hitter Star | pitcher MLBer | pitcher Star |
|---------|--------------|-------------|---------------|--------------|
| Draft+0 | 0.909        | 0.980       | **0.919**     | 0.976        |
| Draft+1 | 0.934        | 0.983       | 0.905         | 0.970        |
| Draft+2 | 0.942        | 0.984       | 0.900         | 0.962        |
| Draft+3 | **0.922**    | 0.992       | 0.893         | 0.972        |
| Draft+4 | **0.963**    | 0.982       | 0.878         | 0.937        |
| pooled  | 0.927        | 0.983       | 0.907         | 0.969        |

Two unexpected patterns surfaced from the per-stage view:

1. **Hitter late stages USED to REGRESS with the full pipeline
   relative to raw comp.** Pre-2026-05-25 Draft+3 went raw 0.939
   → full pipeline 0.920 (-0.019), Draft+4 raw 0.971 → full 0.958
   (-0.013). Sweeping the FV prior weights ruled them out as the
   cause; sweeping ``comp_weight`` per-stage isolated it to the
   GBM blend — at later hitter stages the MiLB sample is rich
   and the GBM hurts. **Shipped 2026-05-25:** stage-conditional
   ``comp_weight`` in ``ensemble._COMP_WEIGHT_BY_STAGE_BY_TYPE``
   — hitter Draft+3/+4/+5+ now use 0.8 (was 0.4); pitcher and
   early-hitter stages unchanged. Recovers Draft+3 to 0.922
   (+0.0023 vs prior pipeline output) and Draft+4 to 0.963
   (+0.0045), with Star AUC bumps of +0.0034 and +0.0064
   respectively. Headline AUC lift: hitter MLBer 0.9219 → 0.9235
   (+0.0016), Star 0.9852 → 0.9864 (+0.0012). The table above
   reflects the post-ship state.

2. **Pitcher full-pipeline AUC DECREASES with stage** (0.919 at
   Draft+0 → 0.878 at Draft+4). Opposite of raw comp. The FV prior
   dominates at Draft+0 and contributes less signal at later stages
   as MiLB sample grows. Not necessarily wrong — late-stage pitcher
   Stars are often relief-archetype velocity-jump breakouts no
   model can predict — but it suggests the pitcher headline at
   later stages is signal-floor-bounded, not architecture-bounded.

**Revised "ceiling" claim:** the model is closer to its ceiling
than the pre-2026-05-25 framing of "0.92/0.94 AUC, near the
ceiling" suggested, but not as close as that single number implied.
Real headroom is concentrated in:

- ~~**Hitter Draft+3/+4 pipeline regression**~~ — CLOSED 2026-05-25
  via stage-conditional comp_weight (see above).
- **Hitter Draft+0 MLBer AUC 0.909.** ~0.02-0.03 reachable with
  trajectory/sequence signal or earlier-cohort pool extension.
- **Career WAR RMSE 3.2-3.3 hitter / 1.7-3.0 pitcher per-stage.**
  Unchanged by the pipeline (acts on tier_probs, not WAR mean).
  Distributional WAR bands surface spread but don't tighten the
  mean. The WAR mean projection is wide everywhere.

Full per-stage tables (raw comp AND full pipeline, both player
types) in ``data/validation/walk_forward.md``.

**Cross-era validation** — secondary cohort at as_of=2020 also
runs in ``data/validation/walk_forward.md``. AUCs come out higher
on 2020 (hitter MLBer 0.760, pitcher Star 0.962) but this is
PARTIALLY ARTIFACTUAL: 2020 holdout has pitcher Star rate 0.011
(5 stars in 457 pitchers!) and hitter Star rate 0.037 (15 in 409),
so the AUC is computed against tiny positive-class counts. Younger
holdout cohorts haven't accumulated career WAR yet — most stars
haven't materialized. The 2020 numbers are useful as a
generalization sanity check but the 2018 cohort remains the
production-relevant headline. Pool composition does help though:
2020 pool has 25% more comps and 3x more FG-FV-graded comps.

### Labels rethink Phase 1: position-adjusted tier reassignment (tested + REJECTED 2026-05-19)

Tested adding per-prospect position-adjusted tier reassignment inside
``CompModel.project`` — instead of using each comp's own
position-adjusted tier (the historical pool default), re-tier each
comp using the PROSPECT's position thresholds (catcher prospect →
all comps re-tiered against catcher 0.65/3.25/9.75/19.5 thresholds).
Intent: with Path B's position weights at 0, catcher prospects often
pull OF/CI comps; the re-tier was supposed to interpret those
careers "as if delivered at catcher's defensive cost", making the
tier display more honest.

**Result: catcher P(MLBer) AUC regressed 0.8745 → 0.8583 (-0.016)
on the honest e2e holdout.** Other position groups unchanged.

Why it hurt: the catcher Bust threshold drops from default 1.0 →
catcher 0.65. Some non-catcher comps with career_war in [0.65, 1.0]
flip from Bust to Platoon-Bench when re-tiered as catcher. This
shifts catcher prospects' raw P(MLBer) non-uniformly — some catcher
prospects gain more "Platoon mass" than others depending on their
comps' career-WAR distribution. The non-uniformity hurts ranking
even though the calibrator is refit on the new tier_probs.

**Reverted.** The Path A per-(level_rank, position_group) Platt
calibrator already handles position effects at the right level
(downstream of comp matching). The catcher gap remains data-bound
(missing MiLB catcher defensive metrics).

### Conservative path: distributional WAR + catcher-gap diagnosis (shipped 2026-05-19)

After Paths A+B, scoped two minor-risk improvements:

1. **Distributional WAR in the prospects table.** The card already
   renders density plots from ``career_war_samples``; the rankings-page
   single-prospect view already shows ``career_war_bands`` as a
   shaded histogram. What was missing: the TABLE view (which most
   users hit first) only surfaced the mean ``projected_career_war``.
   Now ``_calibrated_predict_prospects`` outputs
   ``career_war_p10`` / ``p50`` / ``p90`` and ``peak_war_p10`` /
   ``p50`` / ``p90``, and the rankings page shows the career p10/p90
   alongside the mean by default. The CLI top-N CSV gets the same
   columns. Surfaces what comp pool actually says — a "projected
   8 WAR" headline with p10=0 / p90=22 is a different bet than the
   same mean with p10=6 / p90=11.

2. **Per-position model split for catchers — NOT shipped.**
   Stratified honest e2e (as_of=2018) after Path B:

   | position | n | P(MLBer) AUC | P(Star) AUC | WAR RMSE |
   |---|---|---|---|---|
   | ALL | 3,444 | 0.9219 | 0.9852 | 2.522 |
   | C   |   577 | **0.8745** | 0.9913 | 1.615 |
   | CI  |   706 | 0.9193 | 0.9872 | 2.675 |
   | MI  |   818 | 0.9469 | 0.9991 | 1.790 |
   | OF  | 1,343 | 0.9212 | 0.9767 | 3.079 |

   Catcher P(MLBer) AUC sits ~0.05 below average and ~0.07 below MI.
   The original plan was to fit a catcher-specific CompModel on a
   catcher-only pool, but Path B's biggest finding was that
   *cross-position comps help* (position weights → 0 lifted hitter
   AUC by +0.002 and WAR RMSE by 3.4%). A per-position kNN split
   would undo that benefit. The catcher gap is more likely a **data
   limit** — catcher fWAR is dominated by defensive contribution
   (framing especially), and we have zero MiLB catcher defensive
   metrics. No model architecture fix without the data.

**Known limitation (added to Active known limitations):** catcher
P(MLBer) AUC lags other position groups by ~0.05-0.07. Bound by
missing MiLB catcher defensive metrics, not by model architecture.

### Path B: comp-distance weight audit (shipped 2026-05-19)

Path A audited the FIVE DOWNSTREAM knobs (comp_weight, asymmetric
penalties, injury post-adjust, FV prior). Path B audits the
~25 hand-tuned feature weights inside ``HITTER_FEATURE_WEIGHTS`` /
``PITCHER_FEATURE_WEIGHTS`` and tests the long-held hypothesis that
``highest_level_rank`` was double-counted (weighted in distance and
filtered as a hard ±1-band gate).

Methodology: ``validate.sweep_weight(player_type, feature, [values],
...)`` re-fits CompModel + Calibrator + GBM at each weight value
and reports honest e2e AUC + Brier + WAR RMSE. Pre-built features
are passed in to skip the (expensive) frozen-feature build for
sweeps of multiple weights on the same player_type.

**Findings:**

1. **highest_level_rank double-count: REFUTED.** Sweep 0.0 → 5.0
   showed hitter is Pareto-optimal at the production weight 3.5
   (WAR RMSE peaks; lower weights cost ~0.1 RMSE). Pitcher at
   prod=2.0 trades within bootstrap noise of 3.5. The filter alone
   is not sufficient — the weight tightens matching within the
   surviving ±1 band. **Both kept unchanged.**

2. **Heavy individual weight sweeps** (5 hitter, 6 pitcher,
   ~4-5 values each). Most weights were Pareto-optimal at
   production. Three single-change wins surfaced:
   - hitter ``is_catcher`` 2.5 → 0.0 (+0.0034 P(MLBer), Star flat)
   - pitcher ``age_adjusted_milbe_fip`` 2.0 → 3.0 (+0.0015 P(MLBer),
     WAR RMSE -0.026, small Star regression)
   - hitter ``bb_pct`` 1.5 → 0.5 (+0.0032 P(MLBer), -0.0011 P(Star),
     not shipped — see joint test below)

3. **The big architectural finding** — setting ALL 4 hitter
   position weights to 0 (``is_catcher``, ``is_middle_if``,
   ``is_corner``, ``is_outfielder``) gave a *strict improvement on
   every metric*:

   | metric | prod | positions=0 | Δ |
   |---|---|---|---|
   | P(MLBer) AUC | 0.9199 | **0.9219** | +0.0020 |
   | P(Star) AUC  | 0.9841 | **0.9852** | +0.0011 |
   | Brier MLBer  | 0.0316 | **0.0308** | -0.0008 |
   | **Career WAR RMSE** | **2.611** | **2.522** | **-0.089 (-3.4%)** |

   **Why**: the per-``(level_rank, position_group)`` Platt calibrator
   added in Path A absorbs position-specific tier rate adjustment
   downstream. With that in place, forcing position-aware comp
   matching in the k-NN distance was *over-restricting* the comp
   pool — catchers only matching to other catchers, etc. — which
   thinned the effective pool and degraded comp quality. Relaxing
   the kNN to find position-agnostic comps with downstream
   position-aware calibration gives both better neighbors AND
   correct positional tier rates. **This is the single biggest
   win of Paths A+B combined.**

4. **Pitcher joint tests** — ``milbe_fip=3.0`` alone is the cleanest
   pitcher win. Adding ``is_starter=1.0`` (or 2.0) on top costs
   too much P(Star) AUC. Shipped milbe_fip=3.0; held is_starter at
   4.0. ``bb_pct=0.5`` didn't compound with positions=0 on hitter
   either — most of the hitter win is in positions.

5. **Joint Star/MLBer calibration (Task 12) — NOT IMPLEMENTED.**
   Hypothesis was that independent Platt fits produce frequent
   ``cal_star > cal_mlber`` clips. Measured clip frequency on the
   honest e2e holdout was 0.73% hitter / 0.03% pitcher — too rare
   to justify a calibrator refactor. Worst-case AUC impact bounded
   by clip rate × magnitude, both small. The class-level
   ``TierCalibrator._clip_count`` counter remains the canary if
   the rate ever climbs.

**Shipped (2026-05-19):**

- ``model.py``: ``HITTER_FEATURE_WEIGHTS`` — ``is_catcher``,
  ``is_middle_if``, ``is_corner``, ``is_outfielder`` set to **0.0**
  (was 2.5 / 1.8 / 1.5 / 1.5).
- ``model.py``: ``PITCHER_FEATURE_WEIGHTS`` —
  ``age_adjusted_milbe_fip`` bumped **2.0 → 3.0**.

**Cumulative Paths A+B AUC delta (vs. pre-Path-A):**

| | hitter | pitcher |
|---|---|---|
| P(MLBer) AUC | 0.9186 → **0.9219** (+0.0033) | 0.9331 → **0.9352** (+0.0021) |
| P(Star) AUC | 0.9814 → **0.9852** (+0.0038) | 0.9783 → 0.9763 (-0.0020) |
| Career WAR RMSE | 2.611 → **2.522** (-0.089) | 1.739 → **1.709** (-0.030) |

Hitter pipeline saw the bigger lift. Pitcher P(Star) regressed
slightly within bootstrap noise; pitcher's real win is WAR RMSE.
Full sweep tables preserved in
``data/validation/path_b_findings.md``.

### Path A: honest e2e validation + knob audit (shipped 2026-05-19)

The existing ``validate_model`` measured RAW comp output, so every
knob downstream of the comp model (GBM blend, Platt calibrator, FV
prior, recent-injury post-comp) had been hand-set without a fair
measurement. The pre-existing ``validate_model_e2e`` ran the full
pipeline but used the production calibrator pickle — fit on drafts
2011-2014, overlapping the as_of=2018 eval holdout (2014-2018) by
label, which leaks.

**Built ``validate_model_e2e_honest``** (validate.py:646) — splits
the temporal pool into a calibrator-train sub-pool (drafts 1995-
2006) and a calibrator-fit cohort (drafts 2007-2010); the final
inference CompModel + GBM are fit on the full pool (1995-2010); the
eval holdout (2014-2018) never touches any artifact parameters. The
``_prepare_e2e_artifacts`` / ``_evaluate_e2e`` split lets sweeps
reuse the (expensive) prep across many knob values; ``sweep_knob``
+ ``sweep_asymm_penalties`` are the workhorse helpers.

**Findings against the honest e2e holdout (as_of=2018):**

1. **GBM is genuinely load-bearing.** ``comp_weight=0`` (GBM only)
   gives 0.92 / 0.92 (hitter / pitcher P(MLBer) AUC); ``comp_weight=
   1`` (comp only) gives 0.92 / 0.93. The middle ground at 0.4-0.6
   wins by 0.001-0.018 AUC depending on target. Pitcher optimum is
   slightly higher than hitter — 0.5 vs 0.4 — but the lift over
   production 0.4 is +0.002 AUC, within bootstrap noise. **Kept at
   0.4.**

2. **Pitcher asymmetric penalties** — three trajectory features
   (milbe_kbb_delta below, bb_pct_delta above, k_pct_delta below)
   each contribute ~+0.002 P(Star) AUC; collectively +0.002. A
   fourth feature, ``sample_ip_log below 2.5``, was **vestigial**
   (drop-one cost: 0.0001 P(Star) AUC). **Removed sample_ip_log.**
   Adding ``milbe_fip_delta`` regresses P(MLBer) by 0.0015 —
   confirms the previous rejection.

3. **Hitter asymmetric penalties** — all 9 candidates tested
   (sample_pa_log, milbe_woba_delta in both directions, bb_pct, k_
   pct, iso, age_vs_level) sat within ±0.001 AUC of the empty-list
   baseline. **Kept hitter empty.**

4. **FV prior is highly asymmetric by player type.** Hitter prior
   strictly dominates production at 2× scale (Draft+0 weight 0.90
   instead of 0.45) — P(MLBer) +0.0013, P(Star) +0.0027, Brier
   improves on both. Pitcher prior at 2× regresses P(Star) -0.004;
   at 0.5× gains P(Star) +0.003 but loses P(MLBer) -0.001. **Split
   ``_FV_PRIOR_WEIGHT_BY_STAGE_BY_TYPE`` (calibrate.py:90) with
   hitter at 2×, pitcher at original.** Biggest single lift of the
   pass.

5. **Recent-injury post-comp adjustment is invisible on the
   holdout.** Sweeping ``max_mass`` 0-0.40 at ramp=750 gave
   identical AUCs to within rounding. Sweeping the ramp 300-1500
   was also flat. The 2014-2018 holdout pitchers either don't
   accumulate enough recent IL days to fire the penalty, or the
   few who do don't move the AUC. **Left at production knobs
   (max_mass=0.20, ramp_max=750)** — defensible as cosmetic
   safeguard for current MLB rookies with recent TJ, but provided
   zero measurable lift.

**Cumulative AUC delta from Path A:**

| | hitter | pitcher |
|---|---|---|
| P(MLBer) before | 0.9186 | 0.9331 |
| P(MLBer) after  | **0.9199** | **0.9337** |
| Δ | +0.0013 | +0.0006 |
| P(Star) before  | 0.9814 | 0.9783 |
| P(Star) after   | **0.9841** | 0.9782 |
| Δ | +0.0027 | flat |
| Brier MLBer before | 0.0322 | 0.0253 |
| Brier MLBer after  | **0.0316** | 0.0254 |

Small but unambiguous on the hitter side; pitcher mostly cosmetic.
The bigger value of Path A is the **measurement infrastructure** —
every downstream knob now has a defensible holdout AUC behind it,
and the previous "0.724 / 0.699 hitter/pitcher MLBer AUC" headline
that had grown stale is replaced with current honest numbers
(0.92 / 0.93).

### Pure-prospect mode (Phases 1-4, shipped 2026-05-07)

After the original 9-step overhaul, we narrowed scope to MiLB
prospects only:

- **Phase 1**: dropped foreign-pro veteran support — `is_foreign_pro_origin`
  feature (was weight 5.0), the bypass branch in `_calibrated_project`,
  carve-out in `build_historical_pool`. Foreign-pro vets are filtered
  out of the prospects table and the comp pool. International
  *amateur* signings (De Paula, DSL signings) are unaffected — they
  flow through the standard pipeline via `is_international`.
- **Phase C**: added `signed_age` feature (age at first pro season,
  weight 1.5) and bumped `is_international` weight 0.2 → 0.7. Lifted
  hitter raw P(MLBer) AUC 0.700 → 0.708.
- **Phase 2**: dropped two-way special-casing — players are now
  classified by dominant volume (NL pitchers → pitcher, etc.). Under
  YOUNG cap, only Ohtani would have hit the historical-pool two-way
  threshold; the special case was dead code.
- **Phase 3**: removed Tier 8 (observed-outcome adjustment).
  ``observed_outcome.py`` deleted entirely (~700 lines), along with
  CLI command, validate `--include-tier8`, related tests, refresh.sh
  step. Hard floor was unreachable under YOUNG cap; soft update added
  more noise than signal at small samples.
- **Phase 4**: deleted `international_*` schema + ingestion. Removed
  ``international_ingest.py``, ``intl_loader.py``,
  ``test_international_ingest.py``, ``InternationalSeason`` /
  ``InternationalBattingStats`` / ``InternationalPitchingStats``
  model classes, `ingest-international` / `ingest-intl` CLI commands,
  foreign-pro thresholds in MiLBe, and the foreign-pro bypass +
  stage-walkback in app_data. Methodology page worked example
  rewritten as a domestic AAA hitter trace.

Net effect: ~3,000 lines of code removed across modules / tests /
schema, AUCs published are now production AUCs (no validation-only
lift), mental model simpler ("comp model + calibrator").

### Top-100 alignment + signal additions (shipped 2026-05-07 PM)

After the pure-prospect cleanup, an audit comparing our top 100 to
MLB Pipeline's surfaced an honest-disagreement gap: only 30/100
overlap, Spearman ρ = 0.244. A multi-step push closed the gap:

**Top-100 alignment (~commits 6b2f5c6, ff134b3):**
1. Cleared the stale feature parquet cache — Phase 4 removed intl
   loaders but didn't invalidate the content-hash, so foreign-pro
   vets like Murakami (NPB), Okamoto (NPB), Akiyama (NPB), Chan Ho
   Park were still in the cached prospects table. Cache rebuild
   removed them from top 100 entirely.
2. Bumped ``age_vs_level`` weight 2.5 → 4.0 (hitter) / 3.5 (pitcher);
   Draft+0 stage multiplier 0.8x → 1.2x. Single strongest separator
   between "17yo at AA" and "23yo at AA."
3. Volume-floor dev_stage selection: pick highest-rank stage
   clearing 200 PA / 50 IP, fall back to absolute max-rank only when
   no stage qualifies. Stops mid-season cup-of-coffee thin samples
   from overriding prior full-season stages.
4. Scouting-grade ingest now fetches three FG board URLs:
   ``draft={year}``, ``draft={year-1}``, ``draft=0`` (all-prospects).
   Plus last-name + birth-date fallback matching for FG-vs-MLBAM
   spelling differences ("Leodalis" vs "Leo De Vries").
   ``refresh.sh`` runs ``ingest-amateur-class`` for current + prior
   2 years.

**Modeling signals added on top:**
5. ``age_adjusted_milbe_woba/fip/kbb`` features (commit ff134b3):
   adds developmental premium of 0.018 wOBA / -0.10 FIP / 0.012 kbb
   per year young-for-level. Coefficient empirically calibrated from
   regression of career_WAR ~ milbe + age_premium + interaction on
   1995-2010 hitter pool. The kNN cannot learn this from neighbor-
   finding alone — historical pool is sparse on young-for-level
   prospects, so encoding the premium in the production signal lets
   it find appropriate elite-producer comps.
6. **Injury data ingest** (commit ff92c6f): ``injury_ingest.py``
   parses MLB StatsAPI ``/api/v1/transactions`` IL events. 47,883
   events ingested across 2010-2026, covering 16,863 distinct
   players. Per-player cumulative timeline aggregated at
   feature-build time. New comp-distance features for pitchers
   (tj_history weight 2.5, arm_injury_count 1.5, il_days_career
   0.5, il_count_career 0.5) and lighter for hitters (il_days 0.5,
   il_count 0.3). Pitcher P(Star) AUC 0.810 → 0.835 (+0.025).
7. ``ingest-pipeline-top100`` path (commit e56dafe): stamps
   ``pipeline_fv`` onto ScoutingGrades for the 100 already-signed
   Top-100 prospects (FG kept authoritative for grade splits;
   pipeline_fv added as parallel field). Real disagreements
   surfaced — Made FG=37 vs Pipeline=55, Griffin FG=47 vs Pipeline=60.
8. ``fv_blend = mean(fg_fv, pipeline_fv)`` single column (commit
   d24f7e8): replaces separate fg_fv + pipeline_fv kNN features.
   Pipeline_fv has 0% historical-pool coverage so as a separate
   column it median-imputed uniformly and was inert; the blend
   inherits fg_fv's 30% pool coverage as the dominant signal while
   admitting Pipeline data where both exist.
9. **Recent-injury post-comp adjustment** (commit d24f7e8): an
   earlier kNN-feature attempt regressed pitcher P(MLBer) AUC by
   0.014 because pre-2010 historical pool has zero injury coverage,
   creating an asymmetry. Moving the signal to AFTER the comp
   model fires sidesteps it — the adjustment doesn't depend on
   pool injury data, just the prospect's own recent IL history.
   30-day grace, linear ramp 30→180 days to 0.20 max mass-shift
   toward Bust. Pitcher-only.
10. **Cross-era validation cohort** (commit d24f7e8):
    ``--secondary-cohorts`` CLI flag adds cohort runs at additional
    ``as_of_year`` values to the report, useful as a generalization
    sanity check. The 2020 cohort ships in the daily run.

Cumulative AUC progression today (Honest Design A, as_of=2018):
- Hitter P(MLBer) 0.707 → 0.724 (+0.017)
- Hitter P(Star)  0.918 → 0.916 (flat)
- Pitcher P(MLBer) 0.694 → 0.699 (+0.005; the 2026-05-11 asymmetric
  comp-distance penalties broke the ~0.69 floor previously attributed
  to the MiLB-Statcast gap — and then extended to trajectory deltas)
- Pitcher P(Star) 0.803 → 0.847 (+0.044)

Top-100 vs MLB Pipeline: overlap 30 → 43, Spearman ρ 0.244 → 0.445.

### Overhaul (shipped 2026-05-06)

A 7-step model overhaul addressing Wave 5 + open Limitations,
validated step-by-step against the same honest baseline:

| Step | Change | Effect on hitter raw P(Star) AUC |
|---|---|---|
| 1a | Design A walk-forward (as_of=2018, lookback=5, maturity=8) | baseline 0.744 |
| 1b | Star labels: rate-based + volume floor (career WAR ≥ 20 hitters / 15 pitchers) | 0.693 (harder labels, expected drop) |
| 1d | `sample_pa_log`/`sample_ip_log` in comp distance, heavy at Draft+0/+1 | 0.697 (pitcher Draft+0 +0.086) |
| 2 | Position-level aging curves (catcher 22.1y at A vs MI 21.65y at A) | 0.696 (foundational; sets up Step 3) |
| 3 | Position-adjusted hitter tier thresholds (C × 0.65, MI × 0.85, OF × 1.0, CI × 1.10) | 0.705 |
| 4 | Defensive proxy features (`pos_def_value`, `position_stickiness`); off at Draft+0/+1 | 0.700 |
| 5 | Pitcher Statcast bilateral-gated bonus enabled at 0.30 | unchanged in walk-forward (no MLB-stage holdout); production-only effect |
| 6 | **Two-way threshold tightened (200 PA / 50 IP → 1000 PA / 200 IP)** | **0.821** (NL pitchers like Greinke / Kershaw / Hamels were misclassified as two-way and excluded from pitcher pool — recovery added 374 pitcher pool rows + 132 hitter pool rows) |
| 8.1 | **Pitcher Star = volume-only** (drop the rate route for pitchers) | **+0.172 pitcher raw P(Star)**, +0.026 pitcher Tier 8 P(Star) |
| 8.3 | Continuous `sp_fraction` in pitcher comp distance | within bootstrap noise, harmless — kept |
| 8.6 | Pool floor lowered 2005 → 1995 (deeper back catalog of comp signal) | +0.012 hitter / +0.005 pitcher raw P(MLBer); +0.012 hitter / 0 pitcher raw P(Star); Career WAR RMSE −0.03 hitter |
| 9.1 | **Hitter Star = volume-only** (mirror of Step 8.1 for hitters) | **+0.059 hitter raw P(Star)** (0.852 → 0.911); −0.010 hitter Tier 8 P(Star). Net: model is fundamentally better at ranking hitter Stars from MiLB stats; Tier 8 absorbs less because labels are harder. |

**Two biggest single wins:**
1. **Step 6 (two-way threshold)** — recovered NL pitchers as
   legitimate comps; lifted hitter raw P(Star) +0.121, Tier 8
   +0.098.
2. **Step 8.1 (volume-only pitcher Star)** — reliever-archetype
   Stars (Aroldis Chapman, Edwin Diaz) and starter-archetype Stars
   are different populations; mixing them under the rate-OR-volume
   definition admitted unpredictable rate-route Stars. Pure volume
   floor (career WAR ≥ 15) makes pitcher Star MiLB-predictable;
   raw P(Star) AUC jumped 0.642 → 0.814.

Star labels are honest (volume floor admits Halladay / Darvish /
Sabathia who previously lost on rate-only); two-way labels are
honest (only Ohtani in the historical pool); pitcher Star is now
volume-defined to align with what MiLB stats can actually predict.

### Star definition (post-Step-9.1, both volume-only)

**Hitters:** `is_star = is_mlber AND career_war ≥ 20`. Volume-only.
**Pitchers:** `is_star = is_mlber AND career_war ≥ 15`. Volume-only.

The earlier rate-OR-volume definition (rate threshold p85 of
mature MLBer rate stats, 3.711 WAR/600PA hitters / 3.379 WAR/200IP
pitchers) over-rewarded short-career rate-only Stars (Aroldis
Chapman 6.02 WAR/200IP rate, Mike Piazza-type catcher peaks)
which are inherently harder to predict from MiLB stats. Volume-
only makes Stars MiLB-predictable: raw P(Star) AUC jumped
0.642 → 0.814 for pitchers (Step 8.1) and 0.852 → 0.911 for
hitters (Step 9.1).

### Two-way definition

`is_two_way = career_pa ≥ 1000 AND career_ip ≥ 200`. The earlier
(200, 50) thresholds caught any NL pitcher with substantial career
batting (Greinke 654 PA, Kershaw 847 PA, Hamels 851 PA), labeling
them "two-way" and excluding them from the pitcher comp pool.
With (1000, 200), only Ohtani (4329 PA, 527 IP) matches in the
historical pool — the only true two-way MLBer in the data.

### What didn't move walk-forward AUC

Steps 2 (position-level aging) and 5 (pitcher Statcast bonus) did
not move walk-forward AUC measurably. Both are conceptually correct
and benefit production inference at MLB-stage prospects (Step 5)
or improve Step 3's calibration (Step 2), but the as_of=2018
holdout cohort has insufficient MLB-stage members for Step 5's
bilateral-gated bonus to fire, and Step 2's age-curve refinement
is small relative to the position-flag weights already in the comp
distance.

### Resolved by Step 8.1: pitcher Tier 8 P(Star) regression

Step 6 had introduced a small (-0.014) regression in pitcher Tier 8
P(Star) AUC. Step 8.1 (volume-only pitcher Star) recovered and
reversed it: pitcher Tier 8 P(Star) AUC went 0.888 → 0.914 (+0.026).
The remaining headroom on pitcher Star prediction is bounded by
the noise floor (injuries, mechanical changes, late-bloomer relievers
whose stuff jumps from velocity gains in the bullpen).

**Calibrator surfacing snapshot (post-Tier-6A, 2026-05-02):**

| | pre-Tier-6 | post-Tier-6A |
|---|---|---|
| Top `p_bust` plateau cluster | 3,352 strict @ `0.9425` | 21 @ `1.0` |
| Calibrator buckets fit | 2 of 4 (n=4 / n=9 in low buckets) | 6 of 6 (n=355–1086) |
| Top-10 dominant population | plateau-collapsed names | Konnor Griffin / Bryce Eldridge / Walker Jenkins / Blake Burke / JJ Wetherholt — consensus names |

**Active known limitations** (also on Methodology page):

1. **Foreign-pro veterans removed (Phase 1, 2026-05-07).** Yamamoto-,
   Senga-, Sasaki-Roki-class NPB / KBO / CPBL imports are no longer
   in the prospects table OR the comp pool — they're MLB-ready
   imports, not MiLB-pipeline prospects. The bypass logic, the heavy
   `is_foreign_pro_origin` distance feature (was 5.0), and the
   stage-selection fallback are all gone. International AMATEUR
   signings (DSL/FCL) are unaffected.

2. **High-end international amateurs** (de Paula, Acuña-class)
   benefit from the Phase C signed_age feature (weight 1.5) and
   the bumped is_international weight (0.7, was 0.2), which routes
   them to other amateur-signed comps preferentially. FV grades
   are still mostly NULL for them — Phase B (scrape international
   FV grades) would close that gap.

3. **College / Rookie Draft+0 prospects with thin samples** can rank
   higher than their actual signal warrants when their raw `p_mlber`
   lands in the upper segment of the rank-1/2/3 Platt curve (e.g.
   Jacob Krieg). Comp-model overfit on thin samples; calibration
   just propagates it. The Step 1d sample-size distance feature
   helped at Draft+0 specifically; remaining headroom is in
   dev_stage-aware comp-distance penalties.

4. **2026 amateur class — name-match over-permissive.** The amateur
   ingest agent (`amateur_ingest.py`) matches FG draft-board entries
   to existing Player rows by name. Name collisions cause some pro
   prospects (e.g. Andrew Painter — drafted 2021) to slip into the
   amateur pool. **Fix options:** (a) strengthen name-match with
   date-of-birth tie-break, (b) add `draft_class_year` to
   ScoutingGrades. Deferred — V1 functional, contamination small.

5. **Pre-2005 MLB seasons incomplete (Nomo-class).** Some marquee
   names from the 1995-2010 era have partial career data in the DB
   (Nomo: only 2 of 12 MLB seasons). With foreign-pro vets removed
   from the model this matters less — those players aren't comps
   anymore — but for any future revisit it's worth knowing.

6. **Catcher P(MLBer) AUC gap** (added 2026-05-19 conservative
   path). Catchers honest e2e P(MLBer) AUC 0.87, vs middle-infielder
   0.95 and overall 0.92. Likely data-bound: catcher fWAR is
   dominated by defense (framing especially), and we have zero MiLB
   catcher defensive metrics. Per-position model split was
   considered and rejected — Path B showed cross-position comps
   help; splitting kNN would undo that. Unblocks only with MiLB
   catcher defensive data (paid feed).

---

## Potential improvements (post-overhaul scan, 2026-05-06)

A targeted scan of the project after the overhaul + Step 8/9 pitcher
improvements + Round-2 follow-ups, looking for data gaps, dead code,
documentation drift, and remaining model headroom. Items are grouped
by expected impact / effort — not in priority order within a group.

### High-impact (worth tackling next)

- **Injury data ingestion ✅ shipped 2026-05-07.** MLB StatsAPI
  ``/api/v1/transactions`` IL events — 47,883 rows across 2010-2026
  covering 16,863 distinct players. Per-player cumulative timeline
  aggregated at feature-build time. Pitcher comp-distance features:
  tj_history (weight 2.5), arm_injury_count (1.5), il_days_career
  (0.5), il_count_career (0.5). Hitter: lighter weights (il_days
  0.5, il_count 0.3). Pitcher P(Star) AUC 0.810 → 0.835 (+0.025) —
  right in the predicted +0.02-0.05 range. Recent-injury post-comp
  adjustment also shipped (commit d24f7e8) to handle pre-2010 pool
  asymmetry. Old ``injury_loader.py`` (CSV-only) superseded by
  ``injury_ingest.py``.
- **MiLB Statcast (2023+) — confirmed not publicly scrapeable
  (2026-05-07).** Investigated thoroughly. Savant's CSV / leaderboard
  endpoints reject `sport_id` / `sportId` / `level` / `league` /
  `minor` / `minor_id` / `minor_lg` (all silently return MLB data).
  Per-player page embedded `statcast: [...]` JSON is MLB-only — the
  `?stats=statcast-r-{hitting|pitching}-milb` URL flavor only changes
  which UI tab is highlighted; comparison of MLB vs MiLB URL flavors
  for Skenes returned identical data and Skenes' 2023 AAA season was
  missing entirely from both. pybaseball 2.2.7 has zero MiLB
  functions. The MiLB-tab content appears to be standard counting
  stats (table IDs `pitchingStandardMiLB`, `standard-milb-pitching-
  stats`), not Statcast. Remaining paths: headless browser to capture
  the AJAX the MiLB tab fires on click (~3-5h, fragile, no guarantee
  the response carries Statcast at all), or a paid feed
  (FanGraphs+ etc.). Moved to "Won't-do without paid data."

- **Pitcher Statcast 2020 backfill ✅ shipped 2026-05-07.**
  The 60-game 2020 season meant no pitcher reached the loader's
  hardcoded `min=100` Savant threshold. ``fetch_savant_pitching_
  leaderboard`` now takes a ``min_threshold`` arg; called with 25
  for 2020 it landed 217 pitcher rows with all four comp-distance
  fields (``avg_fb_velo``, ``avg_fb_spin``, ``xera``,
  ``xwoba_allowed``) populated. Closes the only year-hole in
  statcast_pitching (2016-2025 now contiguous). Surfaced a
  recurring footgun: ``_cache_version`` in ``features.py`` keyed
  on factor / outcome / scouting / max-year counts but NOT on
  Statcast row counts, so any Statcast ingest required a manual
  parquet cache clear. Folded ``statcast_batting`` and
  ``statcast_pitching`` counts into the cache key in the same
  session — Statcast ingest now auto-invalidates.
- **Methodology page Tier 8 removal ✅ shipped 2026-05-07.**
  Page still had "Step 7 — Tier 8: observed-outcome adjustment"
  + the hard-floor section, but ``observed_outcome.py`` was
  deleted in Phase 3 (pure-prospect mode). Removed the entire
  Step 7 block; the page now reflects the 6-step pipeline that
  actually runs (input → MiLBe → comp model → GBM blend →
  calibrator → FV prior). The earlier audit's "lines 131 / 294
  stale" note was wrong — those lines already had the correct
  2014-2018 holdout / 1000-200 two-way / volume-only Star
  references; the real staleness was Tier 8.
- **Statcast batting loader fix ✅ shipped 2026-05-12.** Discovered
  during a rescan: ``avg_ev`` / ``max_ev`` / ``hard_hit_pct`` /
  ``barrel_pct`` / ``avg_la`` were 0% populated across all years —
  Savant's ``/leaderboard/custom`` endpoint silently started returning
  empty cells for those columns (sometime in late 2025), but
  ``xwoba`` / ``xba`` / ``xslg`` / ``sprint_speed`` still work there.
  Added a second fetch against ``/leaderboard/statcast`` (which still
  has EV / barrel / hard-hit / LA) and merged on player_id+year.
  Batting Statcast 2015-2026 now has 85% population on all five EV-
  family columns (the 15% miss are players with <100 BBE who only
  show up in the xwoba endpoint). Walk-forward AUC unchanged at
  as_of=2018 since the bilateral-gated bonus rarely fires for that
  holdout (few MLB-stage prospects); production benefit lands at
  current MLB-rookie inference where the bonus now actually carries
  three more features.

### Medium-impact

- **Pre-2005 MLB season backfill (Nomo-class).** Per task #11, some
  pre-2005 MLB careers are incomplete (Nomo only has 2 of 12 MLB
  seasons in DB). Affects outcome labels for ~10-30 marquee names
  who span the 1995-2010 pool. Backfill via Baseball Reference player
  pages. ~30-60 min, low risk.
- **``signing_bonus`` coverage.** Only 44.8% of post-2005 drafts have
  a signing bonus. Step 1d / Tier 6D #22 weighted ``signing_bonus_log``
  heavily at Draft+0/+1, so missing bonuses fall back to median-
  imputation, which is a real signal loss. ``bonus_backfill.py`` was
  Wave 2's tool; could extend coverage.
- **Foreign-pro calibrator revisit.** The current FP bypass is a
  known approximation. With volume-floor labels and the 1995+ pool,
  the FP-specific historical cohort might now support a learned
  per-bucket Platt that beats the bypass. Needs a held-out FP
  validation cohort to test — currently zero FP players in the
  2014-2018 holdout, so the test set has to be constructed
  manually (e.g., backtesting projections for Yamamoto / Senga /
  Imanaga at their NPB peaks against their actual MLB outcomes).
- **Per-position calibrator ✅ shipped 2026-05-07.** Hitter
  calibrator now fits an additional ``(level_rank, position_group)``
  Platt curve per cell with a min-15-row floor; sparse cells
  (e.g. catcher at MLB) fall back to the level-only curve, then
  blanket. Pitchers unchanged (no position_group). Brier on the
  2014-2018 hitter holdout (n=2208): blanket 0.1786 → level-only
  0.1757 → **level+pos 0.1717** (-2.3% relative). All four
  positions improve, catchers most (-0.0061). Largest single
  effect: AA catchers at raw P(MLBer)=0.50 calibrate to 0.517
  vs the level-only 0.367. Walk-forward AUC unchanged
  (calibration-invariant by design).
- **Position-stratified walk-forward report ✅ shipped.** Headline
  AUC now broken down by C / MI / CI / OF for hitters and SP / RP
  for pitchers, with a 20-row floor. Current state (as_of=2018):
  catcher P(MLBer) AUC 0.681 vs MI 0.813 — catchers are the weakest
  hitter group at MLBer prediction. SP P(MLBer) AUC 0.624 is the
  weakest overall. P(Star) AUC is high across every position group
  (hitters all ≥ 0.887, pitchers ≥ 0.826) — Step 9.1's volume-only
  Star definition pays off everywhere.

### Low-impact / cleanup

- **``players.position_group`` is 99.7% NULL** (56 of 18,869 drafted
  post-2005). Features.py recomputes it at runtime from
  ``Season.position``, so the players-table column is dead. Either
  backfill from current data or drop the column.
- **``park_factors`` DB table is empty.** ``park_factor()`` uses a
  hardcoded module-level dict (``MLB_PARK_FACTOR`` /
  ``MILB_PARK_FACTOR``). Either populate the table from a real
  per-year park factor source (BR has them) and switch the
  function to query DB, or drop the schema. Current state is
  just confusing — schema implies DB-backed factors that aren't
  there.
- **``statcast_pitching.stuff_plus`` and ``command_plus`` columns**
  exist with 0% population. Either ingest (FanGraphs paid) or drop
  the columns.
- ✅ **``injury_loader.py`` removed (2026-05-11).** CSV-only legacy
  loader and its ``diamond ingest-injuries`` CLI command deleted —
  superseded by ``injury_ingest.py`` + ``ingest-injuries-mlb``.
- **Tests for orphan modules.** ``api_client``, ``history``,
  ``ensemble`` lack dedicated test files. Smoke tests cover the
  integration paths but not unit semantics. Low priority — no
  observed bugs in these modules. (``comps.py`` was deleted
  2026-05-12 — broken import after a model.py rename, zero
  callers; current comp logic lives in ``model.CompModel``.)
- **Asymmetric comp-distance penalties ✅ shipped 2026-05-11.**
  Tested on the 2018 walk-forward holdout — split decision by
  player type. Hitter: symmetric is correct (any nonzero
  asymmetric factor regressed catchers most, -0.041 at C with
  factor=2.5; trajectory deltas tested too — all within noise,
  WAR usually regressed). Pitcher: asymmetric **helps** across
  four features — ``sample_ip_log`` (factor=2.5 below, low-IP
  comp = noisier outcome label) plus three trajectory deltas
  (``milbe_kbb_delta`` f=2.0 below, ``bb_pct_delta`` f=2.0
  above, ``k_pct_delta`` f=1.5 below — comps on a worse
  trajectory than the prospect are less applicable matches).
  Total lift: P(MLBer) 0.687 → 0.699 (+0.012), P(Star) 0.832
  → 0.847 (+0.015), WAR RMSE 4.105 → 4.076 (-0.029). RP
  P(Star) the biggest single position-cell gain: 0.907 →
  0.942 (+0.035). ``milbe_fip_delta`` was tested too but
  regressed both AUCs alone and was omitted.
  ``_ASYMM_PENALTIES_BY_TYPE`` in ``model.py`` carries the
  per-type config; framework is open to more features.

### Won't-do (data unavailable or marginal)

- **DRS at AAA / catcher framing** — requires FanGraphs+ paid feed.
- **Stuff+ at MiLB** — paid feed.
- **MiLB Statcast (2023+)** — confirmed unscrapeable from public
  Savant surfaces (2026-05-07; see "MiLB Statcast" entry above).
  Available via paid feeds; deferred until one is in scope.
- **Pitch-shape clustering** — marginal beyond existing per-stat
  Statcast bonus.
- **Year-aware Season.org backfill** — needs PDP-shuffle history
  scraping (CLAUDE.md Wave 6 #3); current coverage 71% is good
  enough for the org-rollup use case.
- **Current-year-thin sample-weight override (V1, tested + rejected
  2026-05-25).** Motivation: mid-season (April-June) prospects with
  60-150 PA at a new level produce noisy rate stats that swing
  projections through the season. Added ``_is_current_year_thin``
  helper + 2.5× boost on ``sample_pa_log``/``sample_ip_log`` for
  prospects whose latest stage is in DEFAULT_SEASON_END AND whose
  ``current_year_pa < 250`` (or ``current_year_ip < 60``).

  **Result on current 2026 prospects:** override fires for ~621
  hitters / ~423 pitchers (5-7% of pool). Headline e2e_honest AUC
  unchanged (gating works — historical holdout never triggers).
  But effect magnitude is small: mean |Δp_mlber| = 0.0016 hitter /
  0.0030 pitcher; max single mover ~0.056. Direction is
  bidirectional for hitters (the override changes which comps the
  kNN finds, not how confident the projection is — some thin-
  sample elite-rate hitters now match to thin-sample elites and go
  UP) and one-way down for pitchers (mostly dampening).

  **Why it underperformed:** the existing stage-conditional
  ``sample_pa_log`` weight already does most of the work at late
  stages (Draft+3+ weight is 0.3-0.5 base). 2.5× of a small base
  is still small. The premise that the model was "wildly
  overconfident on 60 PA" was overstated; the existing weighting
  was already doing the right thing.

  **Reverted from production** — model.py helper code retained as
  reference (``_is_current_year_thin``, ``_boost_sample_weight``,
  ``_CURRENT_YEAR_*`` constants) but unwired from production
  callers; app_data.py no longer merges current-year columns into
  feature rows before projection. The override fires only in
  scripts that explicitly add ``current_year_pa`` to rows.

  **If revisited:** the right approach is V2 — population-baseline
  shrinkage at projection time. ``p_mlber_final = w *
  kNN_p_mlber + (1-w) * baseline_p_mlber_at_stage`` where ``w =
  min(1.0, current_year_pa / 300)``. Directly produces stable,
  slowly-converging projections through the season instead of
  fiddling with kNN distance feature weights. ~1 day of work if
  jumpiness becomes a real complaint. Measurement output preserved
  in ``data/validation/current_year_thin_override_v1.json``.

### How these were found

- Schema sparsity scan via raw SQL on every nullable column.
- ``grep`` for "deferred" / "TODO" / "FIXME" markers in code +
  CLAUDE.md.
- Cross-reference of source files against test files to identify
  modules without unit coverage.
- Manual inspection of methodology page against current model
  state (walk-forward year, two-way thresholds, Star definition).

### Architectural audit findings (2026-05-12)

A post-fix-bundle architecture review surfaced several worthwhile
observations. None required code changes beyond what already shipped;
documented here so future-me knows they were checked.

- **Walk-forward AUC measures RAW comp only.** ``predict_prospects``
  in ``model.py`` calls ``model.project()``, not the full pipeline
  (no GBM blend, no calibrator, no FV prior). This is per-design —
  AUC is invariant under monotone calibration changes — but it means
  we have NO measurement of GBM-blend / calibrator tuning quality
  on the holdout. Re-tuning ``comp_weight=0.4`` would need a new
  evaluation harness that runs through ``_calibrated_project`` and
  refits the GBM/calibrator on the walk-forward pool to avoid future
  leakage. Sweep at comp_weight ∈ [0, 1.0] shows IDENTICAL walk-
  forward AUC as confirmation that the validation doesn't hit the
  GBM at all.

- **n_comps sweep:** hitter peaks slightly at n=20 (0.9221 P(MLBer)),
  pitcher monotonically improves toward n=100 (0.9190 / 0.9715).
  Differences are within bootstrap CI; n_comps=30 default retained.

- **FV / scouting tools are 99.6% NaN in the pool, but removing them
  from comp distance hurts AUC** (0.9216 → 0.9132 hitter MLBer). The
  kNN gets useful signal from the 0.4% real-FV comps standing out
  against the imputed background — removing the features collapses
  that signal entirely.

- **GBM Star sample sizes are sparse** (50-93 Stars per stage in
  pool). Star AUC bootstrap CI is wide (P(Star) AUC 0.96 has CI
  [0.88, 0.99]) so the model's Star ranking is harder to validate
  rigorously. Could disable Star GBM and use comp-only for the Star
  target, but no evidence the GBM blend is hurting.

- **Bimodal WAR projections** (e.g. Shane Drohan: p_mlber=0.16,
  projected_career_war=15.9) look paradoxical on dashboards. The
  unconditional ``projected_career_war`` is a comp-weighted mean
  across all comps including busts. For low-p_mlber prospects
  this can be dominated by a few elite-WAR comps. The card payload
  also computes ``conditional_career_war`` (career WAR if MLBer);
  the cached table could surface that for low-p_mlber prospects
  in a future UX pass.

- **The pool's stage-by-stage is_mlber rate climbs monotonically
  with stage**, from 4.9% at Draft+0 to 18.8% at Draft+5+ for
  hitters. This is the survivor signal — players who reach later
  stages have already proven they can. The per-bucket Platt
  calibrator uses these stage-specific empirical rates as the
  target, so projections are anchored to "MLBer rate at this stage"
  not "MLBer rate among all drafted."

- **Hitter asymm re-tested post-fix:** still symmetric is correct.
  Every asymmetric variant regressed AUC slightly. Pitcher 4-feature
  asymm still helps marginally (+0.007 P(Star) over symmetric).

---

## Audit History (Tiers 1-6, complete except deferrals)

A 2026-04-22 methodology audit surfaced correctness, accuracy, and
infrastructure issues. Tiers 1-4 shipped between 2026-04-22 and
2026-04-30. Tier 5 ship-today scope shipped 2026-05-01. Tier 6 (added
2026-05-01 from a top-100 / bust-probability audit) shipped 2026-05-02.
Below are the WHYs, not item-by-item detail.

### Tier 1 — Correctness (shipped 2026-04-22)

Core fix: **factor freeze for walk-forward validation** (no future
leakage), plus 5 smaller correctness items: gate `label-outcomes` on
completed seasons, 10-year maturity buffer on validation pool, separate
`OUTCOME_COLUMNS` from feature columns (`CompModel.fit` asserts no
overlap), Star-threshold cohort cap, survivorship-balanced direction
weights in MiLBe transitions. Asymmetric effect: hitter AUC dropped
from leaky 0.933 → honest 0.882; pitcher AUC *improved* to 0.896
(post-2015 factor changes had been working against holdout). This
established the honest-walk-forward floor.

### Tier 2 — Accuracy upgrades (shipped 2026-04-30)

Seven items adding signal without changing the framework: Statcast in
comp distance (hitter weight 0.30, pitcher 0.00 — every nonzero pitcher
value cost AUC), age-covariate weighting in MiLBe, YoY trajectory
deltas, era-adjusted replacement runs, `AVG_AGE_AT_LEVEL` recomputed
from data, pitcher MiLBe sample floor 20 → 25 IP, K%–BB% as a second
pitcher MiLBe factor (`milbe_kbb`). Net: hitter MLBer AUC 0.882 →
0.896, hitter WAR RMSE −6.6%; pitcher AUCs flat (point estimates
improved more than ranking).

### Tier 3 — Coverage & robustness (shipped 2026-04-30)

Two-way pool exclusion, park-factor coverage audit, pitcher level-rank
weight 3.5 → 2.0 (deduplicates signal already in `milbe_fip`), auto-
refresh calibrator on offseason runs, `milbe_factor_is_fallback`
flag + log warning, `TierCalibrator._clip_count` instrumentation.
Net: pitcher WAR RMSE −15%; hitter AUC softened slightly (two-way
exclusion drops a few informative rows).

### Tier 4 — Infrastructure (shipped 2026-04-30)

Operational hardening, zero model impact: `DEFAULT_SEASON_END=2026`,
FanGraphs scraper retry/backoff + schema validation, launchd alerting
via `osascript` on refresh failure, Alembic baseline migration,
`refresh.sh` split into `--daily` / `--offseason`, `run_over_run_delta`
defined as the most recent snapshot strictly before the latest one.

### Tier 5 — Active model work

| # | Item | Status |
|---|---|---|
| 1 | NPB / KBO / CPBL foreign-pro ingest — `international_ingest.py` scrapes BR register pages → 1,797 seasons across JPCL (506) + JPPL (496) + KBO (426) + CPBL (369). Marquee names populated: Sasaki 4, Yamamoto 7, Senga 11, Murakami 8, Okamoto 11, Ohtani 5, Choo 4, Darvish 7, H. Matsui 10. Schema-only — model wiring (Tier 6D #20) is the next step. | ✅ shipped local 2026-05-03 |
| 2 | High-end international amateur prior — hand-coded FV → outcome-rate prior, blended in `TierCalibrator.transform_tier_probs` after calibration with stage-decay weight (0.45 at Draft+0 → 0.0 at Draft+5+); env switch `DIAMOND_FV_PRIOR=0`. Bonus backfill via `bonus_backfill.py` populated 2,920 / 9,159 picks (32%) for 2005-2014 drafts — unblocks rebuilding the FV prior as a learned per-bucket calibrator (Tier 6D #21). | ✅ shipped 2026-05-01; bonus backfill 2026-05-03 |
| 3 | Rookie-eligible vs strict-prospect filter — `ROOKIE_PA_LIMIT=130` / `ROOKIE_IP_LIMIT=50`, `STRICT_PROSPECT_PA_LIMIT=50` / `STRICT_PROSPECT_IP_LIMIT=20`; sidebar 4-mode radio | ✅ shipped 2026-05-01 |

### Tier 6 — Calibrator overhaul + ingestion repair

Two compounding issues surfaced 2026-05-01:
1. Calibrator was structurally wrong for sub-AAA prospects — a holdout
   selection bug (`fit_calibrator` keyed each historical player on
   `idxmax(dev_stage_rank)` so low buckets contained only stalled
   players) compounded with degenerate isotonic curves to produce
   plateau outputs (3,352 strict prospects shared exactly
   `p_bust=0.9425`).
2. Daily refresh pipeline had **never run**. `refresh.sh:60` passed
   `--start`/`--end` flags `ingest-stats` didn't declare; Click
   rejected with exit 2; trap fired silently. The launchd plist
   `scripts/com.diamond.refresh.plist` had never been loaded.

Status (2026-05-02): ship-today scope landed.

| Sub-tier | Items | Status |
|---|---|---|
| 6A — Calibrator | #1 stage-stratified holdout (selection-bias fix), #2 one-bucket-per-rank + min-size 30→15, #3 Platt scaling replaces isotonic, #5 maturity buffer drafts ≤2014 | ✅ |
| 6A | #4 Bust-specific calibration head | deferred (diagnostic / optional) — examined 2026-05-05; raw P(Bust) ≡ 1 − raw P(MLBer), so an independent Platt fit only differs in curve shape, not information content. Per-bucket conditional calibration already captures the asymmetry that matters. Skip unless P(Bust) Brier specifically becomes a complaint. |
| 6B — Refresh | #6 `ingest-stats --start/--end` flags, #7 `target_year` skip-existing bypass, #8 launchd install + load, #9 sidebar drift warning, #10 `has_current_year_qualifying_sample` flag + "Pre-July sample" badge, #12 `gameLogs` API primitive, #13 Statcast 2026 wired into `refresh.sh --daily` | ✅ |
| 6B | #11 2025→2026 factor blending (Kalman shrinkage) | ✅ shipped 2026-05-06. Per-cell Kalman blend `w·fitted + (1-w)·prior_year_factor` with `w = n / (n + 30)`, applied to target-year cells with n in [1, threshold). Cells with n=0 still fall back to carry-forward; cells already past threshold are untouched. Preserves `is_fallback=True` flag for partial-trust signaling. Eastern League pitching 2026 example: was 1.847 (pure carry-forward) → 1.723 (Kalman) with n=12. |
| 6C — Cards | #14 headline tightening (drop "Possible X" when Bust ≥ 0.65; append " · risky" to Probable X), #15 three new badges (No FV grade, Foreign-pro veteran, MLB-only sample), #16 comp tier-balance one-liner, #18 reverse tier order on Bust headlines | ✅ |
| 6C | #17 calibration-plateau warning | obsoleted by #1 + #3 |
| 6D — Top-100 alignment | #20 wire foreign-pro into `milbe.py` + features (data flows; comp-pool mismatch deferred), #22 add `signing_bonus_log` to comp distance | ✅ shipped 2026-05-03 |
| 6D | #19 FG FV backfill | ✅ shipped 2026-05-05 (1264 historical FV rows, 2010-2023 cohorts) |
| 6D | #21 Replace FV prior with learned per-bucket calibrator | ✅ shipped 2026-05-06 (Wave 3 #1 — Platt curves on (FV → is_mlber/is_star), per player_type, fit at calibrator-fit time on the merged holdout cohort) |
| Wave 3 #2 | Foreign-pro factors now FITTED in MiLBe network. Lowered MIN_TRANSITIONS_CELL from 15 → 3 for foreign-pro leagues only (domestic threshold unchanged). JPCL / JPPL / KBO / CPBL years with ≥3 NPB-MLB transitions now produce real factors instead of level-equivalence fallback. Yoshida P(Star) jumped 0.137 → 0.657 with new factors. | ✅ shipped 2026-05-06 |

Walk-forward AUC implications: Tier 6A changes hit the calibrator
only — published 0.871 / 0.887 / 0.938 / 0.919 AUCs are structurally
preserved. Tier 6D #20+#22 moved hitter MLBer AUC 0.871 → 0.883
and Career WAR RMSE −6% (hitter) / −12% (pitcher); see "State of
the Model" snapshot above for current numbers.

### Tier 7 — Phase 1-7 audit fixes (shipped 2026-05-03)

A three-agent deep audit of phases 1-7 surfaced 19 issues. Fixed in
this batch:

**Critical correctness:**
- **#1 daily refresh stat update path** (`ingest.py`). `_store_*_splits`
  was skipping existing rows entirely; daily ingest wrote nothing for
  any player who already had a stats row. Added `_update_*_stats`
  helpers + an update branch so refreshed in-season stats actually
  land.
- **#4 walk-forward foreign-pro leak** (`features.py`). The `_load_intl_*`
  loaders ignored `as_of_year`, letting 2024 NPB stats feed a 2015-frozen
  feature set. Plus the main `Season` query also ignored it; both fixed
  and threaded through validate.py.
- **#6 `api_client._get` exhaustion** (`api_client.py`). Could
  silently return None on certain transient httpx errors; broader
  `httpx.HTTPError + TimeoutException` catch and a defensive `raise
  RuntimeError` at end-of-loop.
- **#9 DB integrity check after bootstrap** (`db_bootstrap.py`).
  Truncated downloads were silently trusted; added
  `_verify_db_integrity` running `PRAGMA integrity_check`. Removes
  the bad file on failure so the next launch re-downloads.

**Important / quality:**
- **#5 CLI predict / rankings / org-strength** now use the calibrated
  pipeline (`_calibrated_predict_prospects`). Previously emitted raw
  uncalibrated comp output; on-disk PNG/CSV under `data/rankings/`
  no longer disagrees with the deployed app.
- **#7 Platt low-correlation guard** (`calibrate.py`). Reject the
  LR fit when |Pearson r| < 0.05 between raw and outcome — avoids
  one-bucket plateau-collapse on thin folds.
- **#8 stage-gap delta normalization** (`features.py`). Players who
  skip a dev_stage (volume floor) no longer get a 2-stage delta
  labeled as 1-stage. Non-adjacent gaps → NaN, median-imputed.
- **#15 narrowed `db_bootstrap._read_token` bare except** so a
  malformed `secrets.toml` logs a warning instead of being masked
  as "no token set."
- **#16 N+1 → bulk + lru_cache** for
  `_player_has_current_year_qualifying_sample` — the per-card SQL
  round-trips collapse to a single dict lookup.
- **#17 shared `_load_prospects`** in `app_data.py` — all three
  Streamlit pages now use a single cached DataFrame instead of
  three independent caches.
- **#18 deleted dead `PositionSplitHitterModel`** (never instantiated).
- **#13 foreign-pro veteran badge** now keys on
  `is_foreign_pro_origin` (an actual `international_seasons` row)
  instead of the country+no-draft heuristic that mis-tagged
  Japanese amateurs.

**Operational:**
- **#10 snapshot retention** in `scripts/snapshot_db.py` —
  `--keep-releases` (default 14) prunes old `db-*` releases. Caps
  release storage at ~14 × 24 MB instead of unbounded growth.
- **#11 deleted 4 stale `tests/*.pre_rewrite` files** (1089 lines
  of dead test code calling APIs that no longer exist).
- **#12 added smoke tests** for `app_data` (8), `cards` (4),
  `db_bootstrap` (5) — closes the "user-facing layer has zero
  coverage" gap.

**Deferred (with reason):**
- **#3 stage-stratified walk-forward** — published AUC uses
  `idxmax(dev_stage_rank)` per player, while the production
  calibrator's holdout merges all stages. The validation regime
  doesn't match production; the headline AUC under-represents
  early-stage difficulty. Real fix is non-trivial and merits its
  own piece of work.
- **#14 intl position / games** ✅ shipped 2026-05-05. T21 agent fixed
  the parser; a follow-up `data/cache/backfill_null_positions.py`
  re-fetched BR register pages for the 63 players still missing
  position with a 20s rate-limit (vs the agent's 8s). Coverage went
  7% → 97.5% (position) / 99.2% (games). Remaining 26 players × 46
  NULL rows are BR-source-side (DH-only stints, partial-season cup-
  of-coffee entries) — not a backfill issue.
- **#19 Alembic baseline migration** ✅ shipped 2026-05-06. Real
  CREATE TABLE migration via ``Base.metadata.create_all(op.get_bind())``
  in the upgrade hook (and drop_all on downgrade). Future schema
  changes can chain from the baseline; ``alembic upgrade head``
  produces a working DB on a fresh deploy.

### Tier 7 follow-ups (shipped 2026-05-04)

Post-ship work on top of the audit-fix commit. Small, no model
impact — published walk-forward AUCs unchanged.

**Cloud daily-refresh workflow** (`.github/workflows/daily-refresh.yml`).
GitHub Actions equivalent of `refresh.sh --daily` so the deployed
Streamlit app's DB stays fresh without needing a local Mac awake at
7:30 AM PT. Bootstraps from latest `db-*` release via
`db_bootstrap.ensure_db()`, runs `refresh.sh --daily`, snapshots a
new release via `scripts/snapshot_db.py`. Cron `30 14 * * *` (14:30
UTC) plus `workflow_dispatch`. Permissions: `contents: write` for
release management. Sets both `GH_TOKEN` (for `gh` CLI) and
`GITHUB_TOKEN` (for `db_bootstrap.py`) from the auto-injected
secret. Refresh log uploaded as artifact `refresh-log-<run_id>`
on success or failure (`if: always()`).

**Daily ingest active-years filter** (`ingest.py`). First cloud
run timed out at 30 min — diagnosis from the artifact log was *not*
BR scraping (every request was 200 OK to `statsapi.mlb.com`);
just slow per-request latency on GH IPs across the full 50,449-
player DB. `ingest_stats_async` gains `active_years_lookback`
(default 5). Daily-refresh path restricts candidates to players
with at least one `Season` row in `[target_year - lookback,
target_year]` — drops 50,449 → 19,517 (61%). CLI flag
`--active-lookback` exposed for override; lookback=0 disables.
Workflow timeout bumped 30 → 60 min for margin.

**Repo cleanup.** Tightened `.gitignore` to untrack derived outputs
that were polluting every commit: `data/cards/*.png`,
`data/rankings/`, `data/cache/*.parquet`, `data/refresh_stamp.txt`,
`.claude/` (session lock + per-machine settings). Files kept
tracked because the deployed app or stable inputs need them:
`data/models/*.pkl`, `data/projection_history.jsonl`,
`data/cache/team_parent_map.json`, `data/fonts/`,
`data/images/headshots/`, `data/statcast/raw/`, `data/validation/`.

**Card legend fix.** `_draw_projection_trajectory` was reversing
the vertical tier-color legend when `headline_tier == "Bust"`
(original Tier 6C #18 behavior — meant to keep dominant signal at
top). The legend is a color key, not a ranked list, so flipping it
made cards like Josue De Paula's read upside-down. Now always
Elite-top → Bust-bottom regardless of headline. Stacked bars
remain in fixed Bust→Elite L→R order.

**Welcome metric fix.** "Hitters / Pitchers" tile was overflowing
the 5-column metric layout (e.g. `4,502 / 4,413` truncated to
`4,448/4,…`). Switched to abbreviated `X.Xk / Y.Yk` format.

### Tier 8 — Observed-outcome adjustment for in-MLB prospects (shipped 2026-05-05)

The comp model is structurally backward-looking — for a prospect
already in MLB and putting up superstar numbers (Skenes is the
canonical example), the nearest neighbors still include young aces
who flamed out, dragging P(Bust) up against rate-stat evidence
that screams Elite. Tier 8 lifts probability mass off Bust when
the model can *see* the player succeeding.

**Implementation: Bayesian post-calibration update.** Sits AFTER
`TierCalibrator.transform_tier_probs` + FV prior in
`_calibrated_project` — last adjustment before output.

Module: `src/diamond_projections/observed_outcome.py`. Per-tier
Gaussian Naive-Bayes likelihood fit on mature historical MLBers
(`first_mlb_year ≤ as_of_year - maturity_years`, default 10). Stat
panels: hitter (WAR/PA, wOBA, K%, ISO); pitcher (WAR/IP, FIP, K%,
BB%). Single-class fit per `(tier, stat)` to keep Star tier (~30-180
samples) tractable.

Pipeline at projection time:
1. Gate: skip if `mlb_pa == 0` (hitter) / `mlb_ip == 0` (pitcher).
2. Soft Bayesian update — gated at ≥400 PA / 50 IP. Below the gate,
   the soft update is skipped (small-sample rate stats are too noisy
   to outperform the raw prior; grid-search confirmed). Posterior ∝
   prior × likelihood^w with `w = n / (n + n0)`.
3. Hard floor: ≥500 PA / 200 IP AND ≥2 WAR → Bust=0, renormalize the
   four MLBer tiers. They ARE an MLBer.

**Walk-forward effect** (raw comp prior + Tier-8 update,
`as_of=2015`, holdout 2016-2019, see `data/validation/walk_forward.md`):

| | hitter raw | hitter Tier 8 | pitcher raw | pitcher Tier 8 |
|---|---|---|---|---|
| P(MLBer) AUC | 0.915 | **0.965** | 0.853 | **0.992** |

Most of the AUC lift is the hard floor (138 hitter / 97 pitcher
floor cases out of 458/570 holdout). Soft update contributes a
smaller residual; gated to ≥400 PA / 50 IP after grid search showed
ungated soft update degraded the small-sample non-floor cohort
(bayes-only AUC 0.30 vs raw 0.70 without the gate).

**Hyperparameters** (defaults in `observed_outcome.py`):
- `DEFAULT_N0_HITTER = 500.0` PA — shrinkage strength.
- `DEFAULT_N0_PITCHER = 200.0` IP-equivalent.
- `_BUST_FIT_MIN_PA = 100`, `_BUST_FIT_MIN_IP = 25.0` — Bust-tier
  fit pool floor (without it, cup-of-coffee samples bloat Bust's
  Gaussian variance and the likelihood becomes a catch-all).
- `_SOFT_GATE_HITTER_PA = 400`, `_SOFT_GATE_PITCHER_IP = 50.0` —
  below these volumes, only the hard floor fires; soft update is
  skipped.

**Knobs:**
- `DIAMOND_TIER8_SOFT=0` — disable the soft Bayesian update entirely
  (floor-only mode). For hitters this gives slightly higher AUC
  (0.969 vs 0.965); kept the soft update on by default to honor the
  spec and capture any pitcher edge.

**CLI:** `diamond fit-observed-outcome [--as-of-year YYYY]`. Wired
into `refresh.sh --offseason` after `fit-calibration`. Persisted to
`data/models/{hitter,pitcher}_observed_outcome.pkl`.

**Production headline impact (2026-05-05):**
Skenes: P(MLBer) was ~0.85 (calibrator + FV prior) → now 1.00
P(Star) → 1.00 Elite tier. Other current-MLB rookies (Drake Baldwin,
Nick Kurtz, Jacob Wilson, Wyatt Langford, Cade Horton, Chase Burns,
Jacob Misiorowski, Cam Schlittler) all hit the floor and surface at
P(MLBer)=1.0 with their tier distributions reshaped by their actual
rate-stat performance. Pre-MLB prospects (Jackson Mayo, etc.)
unchanged.

**Known limitations / deferred:**
- Soft update under-performs floor-only for hitters (-0.4pp AUC).
  Ship-as-is per spec; revisit with a different likelihood form
  (KDE? quantile-based?) or richer stat panel (wRC+, OPS+, FIP-,
  ERA- — original spec, dropped to avoid park-factor coupling) in
  a future iteration.
- Star cohort cap: not yet checking whether the rate-stat update
  double-counts signal already baked into comp neighbors at a
  given dev_stage. Empirically the AUC gain suggests the overlap
  is small.
- The ``validate_tier8_effect`` walk-forward uses cached features
  (not factor-frozen) because the audit-fix freeze path produces 0
  holdout rows at `as_of=2015` — pre-existing issue with `_build_
  frozen_features`, deferred.

### 2026 in-season caveats

- All 2026 `league_season_factors` are `is_fallback=True` until same-
  year cross-level transitions accumulate (~July). Mid-season cards
  carry the fallback flag.
- Daily refresh skips `label-outcomes` / `train-comp-models` /
  `fit-calibration` / `fit-observed-outcome` — those are no-ops
  in-season.

---

## Phase 6: Streamlit App — removed 2026-11-12

Superseded by the Next.js site and the FastAPI backend. Removed along with
it: `app.py`, `pages/`, `theme.py`, `history.py`, the card and trace helpers
in `app_data.py`, `DEPLOY.md`, `docs/`, and the one-off backfill modules
(`bonus_backfill`, `fv_backfill`, whose data is already in the DB). The
GitHub-release DB snapshot (`scripts/snapshot_db.py`, `db_bootstrap.py`)
and `daily-refresh.yml` stay for the Phase 6 front-office deploy. The old
<https://diamond-projections.streamlit.app> deploy pointed at `main`, so it
stops working once this lands; delete it in Streamlit Cloud.

## Roadmap

### Wave 2 — historical data backfill (fires tonight 2026-05-03)

Two background agents fire one-time:
- **Bonus backfill** (2026-05-03 8:45 PM PT) — populates `Player.signing_bonus`
  for 2005-2014 drafts. Sanity-check Trout / Judge / Bellinger.
- **Japan/Mexico** (2026-05-03 10:45 PM PT) — populates `international_*` for
  NPB / KBO / CPBL / LMB. Sanity-check Darvish / Yamamoto / Senga / Ryu.

Original 2026-05-15 dates moved earlier 2026-05-02 — both routines
ingest historical data that doesn't change between dates, no
data-freshness reason to wait. If either hits a dead end (paywall,
schema change), that's a "raise hand" moment.

**First validation move once both PRs merge cleanly:** rerun `validate`
with the new data and **no other changes**. That's the cleanest
baseline against which to measure subsequent improvements; tells you
how much of the headroom was data vs modeling.

### Wave 3 — post-data model work (the real Tier 6D)

Once Wave 2 lands, several pieces become learnable:

1. **Replace the hand-coded FV prior** with a learned per-bucket
   calibrator. Fit Platt curves per `(level_rank, fv_tier)` cell on
   2011-2014 holdout. If AUC improves, retire the heuristic in
   `calibrate.py`.
2. **Wire NPB / KBO / CPBL / LMB into `milbe.py`.** Add foreign-pro
   leagues to the league set; let the network method fit equivalency
   factors directly from observed transitions (Darvish NPB→MLB, Ryu
   KBO→MLB). NPB veterans then get translated stats and the comp
   model sees them through the existing pipeline.
3. **Add `signing_bonus_log` to comp distance** with stage-heavy
   weights at Draft+0/+1.
4. **Re-run walk-forward, update CLAUDE.md** with data-driven AUCs.
   Expect material movement on hitter side.

### Wave 4 — distribution (✅ shipped 2026-05-02)

Public deploy at <https://diamond-projections.streamlit.app>. DB is
snapshotted into a GitHub release per refresh; the app pulls the
latest snapshot at startup. See Phase 6 above + `DEPLOY.md` for the
runbook on each subsequent `--offseason` refresh (one-line:
`python scripts/snapshot_db.py`).

### Wave 5 — bigger bets (long-term)

- **Pitch-level data** (Stuff+, Trackman/Hawk-Eye at MiLB as available).
  Could move pitcher AUC meaningfully.
- **Defensive component** for hitters. DRS at AAA usable; lower levels
  too noisy.
- **Position-specific models.** Catchers and corner OF have very
  different career arc shapes.
- **Better aging curves** by position and level (Open Question #4).
- **Two-way player support in projections** — currently excluded from
  comp pool; becomes learnable once NPB data is in (Ohtani-class
  transitions).

### Wave 6 — small loop-closers

- ✅ **Pipeline ↔ FG amateur dedup (2026-05-05).** T22 known gap.
  FG marks already-signed prior-year draftees on the current draft
  board with a trailing asterisk (e.g. "Chris Rembert*") — that
  blocked name-based dedup against the existing real-MLB-ID Player
  and produced parallel synthetic + real rows. Four cases on the
  2026 board (Rembert / Curiel / Strosnider / Bell) merged: FG SG
  kept (richer per design), Pipeline SG dropped, FG synthetic Player
  rows deleted. `amateur_ingest._build_player_kwargs` and
  `_find_existing_player` now strip the asterisk so re-runs self-
  heal. Regression tests in `tests/test_amateur_ingest.py::
  TestAsteriskDedup`.

- ✅ **Pipeline ↔ FG position-group encoding unified (2026-05-05).**
  T22 known gap. `_PITCHER_POSITIONS` and `_POSITION_GROUP_MAP` now
  defined once in `amateur_ingest` and imported by `pipeline_ingest`.
  Pitcher set widened to a frozenset union covering both FG (SP /
  SIRP / RP / MIRP / P) and Pipeline (RHP / LHP) vocabularies.

- ✅ **Season.org backfill (V1, 2026-05-06).** `scripts/backfill_
  season_org.py` populates `Season.org` from team names: MLB-level
  rows get `org=team`, minor-league rows get the parent via
  `team_parent_map.json` plus a curated 60-name manual override set
  for pre-2021 PDP-era affiliates (Bowie Baysox → Orioles, Tennessee
  Smokies → Cubs, etc.). 200,453 of 280,375 Season rows (71%)
  populated. Remaining 28% is Mexican League / defunct minor leagues
  / empty team strings — left NULL (the runtime workaround in
  `app_data.load_team_parent_map` continues to handle the surfacing
  fallback). **NOT year-aware** — affiliations that shifted (Astros'
  Texas League: Round Rock 2010, Corpus Christi 2024) get the
  current-snapshot stamp regardless of year. Stress test cohort:
  Round Rock 2010 era rows are tagged "Texas Rangers" (since that's
  who Round Rock affiliated with in the override map's reference
  era), even though Astros owned Round Rock 2000-2010. A year-aware
  fix needs PDP-shuffle history scraping; deferred.

### Yearly rhythm (recurring)

- **Each offseason** (Oct-Feb): full retrain via `refresh.sh --offseason`.
  Walk-forward re-validation. Top-100 rerender.
- **Mid-season** (~July): 2026 league factors stabilize, fallback flags
  clear, 2026 prospects come out of low-confidence.
- **Post-draft** (late July): ingest new draft class, regenerate cards.

---

## Open Questions

1. Does adding draft position (round/pick) as a feature help, or does it
   bake in scout consensus and create circular bias?
2. When does pitch-level data (Trackman/Hawk-Eye) become reliable enough
   at MiLB to justify ingestion?
3. Can we build a meaningful defensive component into MiLBe, or is
   minor-league defensive data too noisy for it?
4. What's the right aging-curve shape for MiLBe translation? Differs
   by position or level?
5. How should DSL/FCL complex leagues be handled — game contexts and
   competition quality vary wildly within them.

---

## Key Differences from Watch the Stats (Hockey → Baseball)

| Dimension                 | WTS (Hockey)                    | This Project (Baseball)            |
|---------------------------|---------------------------------|------------------------------------|
| Equivalency metric        | NHLe (points-based)             | MiLBe (wOBA / FIP / KBB-based)     |
| Levels translated         | ~20+ hockey leagues worldwide   | 7 MiLB levels + international      |
| Primary predictor         | Scoring rate (P/GP)             | wOBA / FIP component rates         |
| Position split            | Forwards vs Defensemen          | Hitters vs Pitchers + position groups |
| Outcome definition        | 200 GP + positive WAR = NHLer   | 500 PA + 2 fWAR (or 200 IP + 2 fWAR) |
| Star definition           | Top 18.5% career WAR/GP         | Top ~15% career fWAR/PA rate       |
| Data richness             | Mostly scoring                  | Statcast EV/LA, Stuff+ at MLB+AAA  |
| Development path          | Linear (junior → pro)           | Structured levels (A → AAA → MLB)  |
