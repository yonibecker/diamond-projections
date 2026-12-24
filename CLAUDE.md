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
Top 100, Organizations, and Draft. **Added 2026-11-16** (front-office
features, see "Front-office pages" under Phase 4): Teams, team pages, Trade,
Free agents, Extensions, CSV export and projection history. **Methodology
is off the site since 2026-11-16** (user request): its source is kept in
`web/src/app/_methodology/` (Next.js doesn't route `_` folders); rename it
back to restore. The approved visual mock is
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
- **API.** `RESPONSE_REVISION` is 12 (3 added the means), and the chart line is the per-season
  mean.

**Model: unified comp paradigm, split feature pipelines.**
- The prospect model was **rebuilt 2026-11-13** as a stats-only WAR model:
  similarity-weighted comps plus a WAR regressor, with no tiers and no
  scouting grades (see "Stats-only prospect WAR model" under Phase 2). The
  tier pipeline described under Phase 3 below (comp → GBM → Platt → FV
  prior) no longer drives any number on the site. **Retired from the code
  2026-12-16** (see "Tier pipeline retired" under Phase 2); its history is
  in `docs/model-history.md` and git.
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

### Front-office pages (built 2026-11-16)

- **`/teams`** (`TeamsView`, `GET /teams`): one row per club, sortable,
  with each column's rank. Projected roster = `contract_status` pre-arb,
  arb or guaranteed (`store.ROSTER_CONTRACTS`); its next-season WAR (the
  first projected season's mean, from `player_trajectory_points`) and
  next-3 WAR; org surplus (every org player); farm = the 30 best prospects
  by RoC mean (`FARM_SIZE`), summed RoC and surplus. Free agents signed to
  MLB deals but without terms count on the roster at $0 surplus.
- **`/teams/<ORG>`** (`TeamView`, `GET /teams/{org}`): summary tiles, the
  projected roster grouped Lineup / Rotation / Bullpen by position, and the
  top 30 prospects.
- **`/trade?t1=<ORG>&t2=<ORG>&a=…&b=…`** (`TradeView`): pick two teams
  (2026-11-16; it was "Side A/B" at first), then the players each team sends
  (up to 12), searched within that organization; an empty search lists the
  club's most valuable players. Each team receives what the other sends;
  changing a team clears its list. Players come from `/players/{id}`. Totals add means (expectations add; quantiles
  don't, so ranges stay per player). The verdict names the team that gains
  surplus, with next-3 and RoC WAR edges. Surplus is club-agnostic: controlled seasons at
  $8M/WAR, so a free agent's is $0.
- **Export CSV** (Rankings filter bar, `lib/csv.ts`): pages `/rankings`
  1,000 rows at a time with the current filters and sort.
- **Projection history** (`GET /players/{id}/history`, the detail panel's
  "Projection history" table): `player_projection_history` (Alembic
  `f6b8d0e2a4c7`, backfilled from the snapshots in the DB). `write_snapshot`
  adds a row only when a player is new, the model version changed, or a mean
  moved ≥0.1 WAR / ≥$0.5M (`snapshot.history_rows`): one row per player per
  daily snapshot would be ~13k rows a day. No FK, so rows survive snapshot
  pruning; `scripts/build_api_db.py` copies the table whole.
- **Second round (2026-11-16)**, from snapshot fields added then
  (`surplus.by_season` with `cbt_m`, `rule5_eligible_season`, `dist`):
  - Team page tabs: Roster (+ **non-tender candidates**: next season an arb
    year the surplus model non-tenders, or expected salary ≥80% of expected
    value), Farm (+ **Rule 5 list**), **Payroll** (expected cost and CBT
    charge by player and season, against 2026's thresholds $244/264/284/304M
    carried forward), **Needs & targets** (next-season WAR by position vs the
    league median; for the three biggest gaps, controlled players elsewhere
    by next-3 WAR, each linking into a trade).
  - **Rule 5 eligibility** (`snapshot.rule5_first_eligible`): signing year
    + 4 if signed at 18 or younger, + 3 if older (age at June 30). Signing
    year = draft year, else the first pro season (a stand-in for IFA dates).
    A player counts as protected when he has MLB service, an MLB level or a
    40-man selection as his latest move, because payroll pages list only
    part of a 40-man roster.
  - `value.surplus_value`: a non-tendered row now carries the would-be salary
    and value (informational; totals still stop there).
  - **Free agents** (`/free-agents`): MLB FAs with fair AAV by length =
    Σ mean WAR (floored at 0) × $8M / years. No market inflation, so these
    run below real contracts for stars.
  - **Extensions** (`/extension?player=`): break-even AAV by length =
    (value − status-quo surplus) / years. On expected values it equals the
    player's expected pay without a deal, so the page shows the discount vs
    break-even rather than a "zone of agreement".
  - **Trade**: chance each side comes out ahead (4,000 independent draws
    from each player's `dist`, seeded) and the payroll / luxury-tax effect
    for the next three seasons.
  - **No more reload feel**: rankings keep the previous rows (dimmed) while
    a new query loads; the detail panel keeps the previous player until the
    next loads; the trade page fetches each player once (`usePlayers`);
    filters and sorts use `replaceState` (no history entry per click).
  - **Layout (2026-11-16)**: Free agents, Trade and Extensions use the
    Rankings layout: a filter bar, a compact table or builder on the left and
    a right-hand panel (the player `DetailPanel` on Free agents and
    Extensions, a sticky trade summary on Trade). `DetailPanel` takes an
    optional `extra` slot and an optional compare handler.
  - **Header**: nav links sit right after the brand (reserved width) with a
    spacer before page-specific tools, so they don't move between pages.
- **Third round (2026-11-16)** (`RESPONSE_REVISION` 6; snapshot fields
  `availability`, `last_org`, `qo_eligible`):
  - **Planner** (`/planner`): a club's roster with moves (remove, acquire by
    trade, sign free agents at an editable years/AAV, default fair 3-yr AAV),
    and the effect on next-season WAR by position vs the league median,
    3-yr WAR and luxury-tax payroll for three seasons. Client-side only;
    the plan lives in the URL.
  - **Market** (`/market`, `GET /signals`, `GET /available`): buy low / sell
    high (300+ PA or 60+ IP regulars on a club, next-season mean minus last
    season's WAR) and the waiver watch (DES / REL in the last 30 days, not
    resolved since; free-agency elections hidden by default).
    `transaction_ingest.availability` tracks it: StatsAPI's "DFA" code is a
    free-agency *election*; designations are "DES".
  - **Qualifying offers** (Free agents, "Qualifying offers" view): free agents
    with one club all season (`qo_eligible`: no "N Tms" FG line) and a
    `last_org`; one projected season's value vs an editable QO amount
    (default $22.0M). Offer if value ≥ QO, borderline at 85-100%. Prior QOs
    are tracked since 2026-12-07 (below).
  - **Free-agent fits** (team page, Needs & targets): for the three biggest
    gaps, the best free agents at that position and whether a fair 3-yr AAV
    fits under the club's tax room.
  - **Contracts** (`/extension`, nav label "Contracts"): the extension tab
    now opens with a plain-English summary, then length → season-by-season
    breakdown with bars → offer, with the verdict in sentences; a
    **call-up timing** tab (`lib/service.ts`): 172 days a service year,
    186-day season assumed; day ≤14 banks a full year, 15-56 likely Super Two
    (2.130), later neither.
  - Top bar: nine links (since the track record). Links never wrap; below
    1680px the data date hides, below 1360px the brand shortens and links
    tighten, below 1020px the links scroll sideways. The breakpoints come from
    measured widths (see the comment in `globals.css`); re-measure when a link
    is added.
- **Share images (2026-11-18)** (`lib/shareCard.ts`, `ShareImage`): a "Share
  image" button on the player panel and the trade summary draws a 1200×675
  PNG (rendered at 2×) on a canvas, always dark theme, with a preview and
  Download / Copy. Headshots and logos load with CORS (MLB's CDN allows it)
  and fall back to initials if a tainted canvas would block export. The
  site URL is left off on purpose: the deploy is internal.
- **Redesign (2026-12-06)** (`web/DESIGN.md`): Linear-style surfaces with one
  emerald accent; every muted text color ≥4.5:1. Accessibility fixes from an
  audit against Vercel's Web Interface Guidelines: the trade and plan summaries
  stay visible below 900px; one `<h1>` and a main landmark per page (the skip
  link was removed 2026-12-06 at the user's request);
  clickable rows hold a real button; the share preview and the phone player
  sheet are focus-trapped dialogs (`lib/useModal.ts`); player searches are
  ARIA comboboxes with arrow keys (`lib/useCombo.ts`); number fields can be
  cleared while typing (`NumberInput`); the team tab and free-agent view and
  type live in the URL (`lib/urlState.ts`); dates follow the viewer's locale.
- **Fourth round (2026-12-06)** (`RESPONSE_REVISION` 7):
  - **Decisions** (`/decisions`, `GET /decisions`, `store.decision_rows`):
    every remaining club / player / mutual / vesting option and opt-out
    league-wide (salary and buyout parsed from `contract.options`), plus next
    season's close arbitration calls (the non-tender rule). The call is the
    surplus model's own decision for that season; `margin_m` is value − salary
    when the club decides, salary − value when the player does. Options with no
    modeled season are `moot` (control ends earlier) and hidden in the UI. The
    2027 options and non-tenders had already been decided by the snapshot date,
    so the list starts with 2027 arb and 2028 options.
  - **Projected standings** (Teams → "Projected standings", `lib/standings.ts`):
    wins = 81 + roster next-season WAR − the league average (centred, because
    unsigned free agents' WAR is on no roster); division and playoff odds from
    10,000 seeded seasons with wins ~ Normal(projection, 8). The Planner shows
    the projected record and playoff odds with the plan.
  - **Trade finder** (`/trade/finder`, `lib/finder.ts`): for a club and a
    position (default: its biggest gap vs the league median), controlled players
    elsewhere who beat its best there by next-3 WAR, each with the cheapest fair
    package (1-3 of the club's 40 most valuable roster players and prospects;
    surplus ≥ the target's and ≤ 25% + $3M over; fewer players, prospects and
    the partner's three biggest gaps preferred). Targets with negative surplus
    cost nothing. "Open in Trade" fills the builder.
- **Draft picks and cash in trades (2026-12-07)** (`RESPONSE_REVISION` 8;
  `pick_value.py`, `GET /draft-picks`, `meta_json.draft_picks`): each side of
  the Trade builder can add up to 4 picks (#1-80; MLB lets clubs trade only
  competitive balance picks, which the select's tooltip says) and cash in $M
  (`pa`/`pb`, `ca`/`cb` in the URL).
  - **Pick value** = what players drafted around that slot (drafts 2005-2015,
    control observed through 2026) gave their club, priced like a prospect's
    surplus: realized fWAR (2020 prorated) through `surplus_value` with the
    modeled control schedule from debut, minus the slot's mean signing bonus
    (drafts 2019-2024). Never-MLB players are 0 before the bonus. As with
    prospect valuations, every control season from debut is charged the
    minimum, busts included.
  - **Smoothing.** The mean by pick is a fitted `a·pick^−b + c` (one slot has
    ~11 players); the spread is a ±max(2, 12%) window of picks with positive
    outcomes scaled to the curve, so the bust share stays empirical. On
    2026-12-07: #1 $78M, #10 $28M, #35 $12.5M, #70 $5.5M.
  - **Cash** counts at face value with no WAR. Neither picks nor cash enter
    the payroll table. Win odds draw picks from their `dist`.
  - **Parity.** The fixture curve (`web/fixtures/draft_picks.json`, made up,
    no RNG) is served as-is; the parity test compares against that file, not
    `api_parity_golden.json` (12k quantiles).
- **Options and the 40-man (2026-12-07)** (`RESPONSE_REVISION` 9; Alembic
  `a8c0e2f4b6d9`):
  - `roster_40man`: MLB StatsAPI `/teams/{id}/roster?rosterType=40Man` for
    the 30 clubs, replaced whole by `ingest-transactions` (non-fatal; it
    refuses a pull with fewer than 30 clubs).
  - `transaction_ingest.option_years`: an option year is a season with 20+
    days on optional assignment, from an `OPT` move to the next recall,
    selection, DFA, release, claim, outright or season's end (Mar 20-Oct 1;
    a September option carries into the next season). Transactions start in
    2010, and the fourth option year isn't modeled.
  - `detail_json.options` = {on_40man, used, left, optionable}; optionable is
    false at 5+ years of service. The panel shows a "40-man" row; the team
    Roster tab lists the 40-man, out of options first; Teams has a 40-man
    column (`forty_man_count`, counted over the ranked population, so a
    roster player missing from it isn't counted).
  - The Rule 5 list now treats `options.on_40man` as protected; snapshots
    without it keep the old guess (MLB service, MLB level, 40-man add).
- **Market AAV for free agents (2026-12-07)** (`RESPONSE_REVISION` 10;
  `market.py`, `detail_json.market`, `/free-agents` `market` + `market_model`):
  - Fit at snapshot time on FanGraphs "Free Agent" contracts on the saved
    payroll pages (70 deals with wWAR ≥ 0.5 on 2026-12-07): AAV = $8.54M +
    $4.75M × wWAR, where wWAR is the 5/4/3-weighted fWAR of the three
    seasons before the deal (LOO RMSE $7.1M; adding age, a square term or an
    isotonic fit didn't help). Deferred deals use the CBT hit.
  - **No length model.** The pages hold only deals running into 2027, so each
    start year is missing its short deals (2026 starts all 2+ years, none
    1-year). A length fit came out long (a 0.7-wWAR 28-year-old at 4 years),
    so the panel compares market AAV with the fair AAV at each length.
  - Below 0.5 wWAR there is no estimate (9 deals, median $1.8M).
  - The fixture curve is `web/fixtures/market.json`, not `meta.json`: the
    `/meta` parity test compares that file exactly.
- **QO history and incentives (2026-12-07)** (`RESPONSE_REVISION` 11;
  Alembic `b9d1f3a5c7e0`):
  - `data/reference/qualifying_offers.csv`: every QO 2012-2026 (165 offers,
    20 accepted), hand-compiled from MLB.com's "History of qualifying-offer
    decisions" with MLBAM ids checked against StatsAPI. `offseason` = the
    season just ended. **Add each November's offers by hand.**
  - `qualifying_offers.load` → `detail_json.qo_history`; `qo_eligible` is now
    false for anyone with a QO (a player gets one per career since 2017; this
    offseason's offers count too). The QO view lists those players; the panel
    shows a "Qualifying offer" row.
  - `contract_ingest.incentive_note`: FG's `incentivesAll`/`incentives` as one
    line in `contracts.incentive_note`, served as `contract.incentives` and
    shown as an "Incentives" row. Not valued in surplus. Every page saved on
    2026-11-12 had empty lists, so the item shape is unconfirmed (strings,
    dicts by their text field, else JSON); it fills after the next re-save.
- **Track record (2026-12-07)** (`/track-record`, nav link 9): the walk-forward
  backtests, labelled as such (live snapshots can't be scored before the 2027
  season ends). Static: `scripts/build_track_record.py` parses
  `data/validation/trajectory_walk_forward.md` and `mlb_walk_forward.md` into
  `web/src/data/track_record.json`; **rerun it after `validate-trajectory` or
  `validate-mlb`**. Shows prospect 7-yr calibration (scatter by projected
  bucket, stacked level), top 5% projected vs realized, 2+ WAR AUC, the
  early-career blend vs either model, MLB next-3 by as-of year (per-season
  corrected, plus the top 10%), and comp vs Marcel. No API change.
- **Parity.** `fixture-api.ts` implements `teams`, `team`, `free-agents`, `signals`, `available`, `decisions` and `history` as
  the reference; `tests/test_api_contract.py` checks the API against the
  golden output. Sums are in `id` order with half-up rounding so both match
  exactly.

### In-season mode and the 40-man rule (2026-12-24)

Model 4.3.0, `RESPONSE_REVISION` 12, Alembic `c0e2a4b6d8f1` (`mlb_standings`).

- **40-man status** (`snapshot.apply_40man`). A player on a club's 40-man
  (`roster_40man`) without a contract row belongs to that club and is
  `pre_arb` or `arb` from his service time. Before, 64 were listed as free
  agents and 349 as minor leaguers on the 2026-12-23 snapshot, so projected
  rosters ran 18-34 deep. A move newer than the roster pull still wins.
  Without a payroll row they carry modeled salaries only.
- **Only finished seasons are history** (`snapshot.default_data_through`):
  a season counts once it is over (Oct 5) *and* its FG rows were fetched after
  that. Until then it is the first projected season. `refresh.sh` runs
  `ingest-mlb-seasons` for the current year from Oct 5 through November.
- **Season underway** (`in_season.py`). `remaining` = the share of games left,
  from `mlb_standings` (`ingest-standings`, daily Mar-Oct), else the calendar.
  - RoC and surplus count that share of this season; next-3 is rolling
    (`r·S0 + S1 + S2 + (1−r)·S3`). Trajectory points stay at a full-season pace.
  - `surplus.by_season[].cost_m` is what is left; `full_cost_m` is the full
    season, which payroll uses. Tender, option and Rule 5 lists move on to the
    next winter (`decision_season`).
  - Projected standings start from the actual records.
- **This year's results** move the draws: `c·n/(n+K) × (observed − expected)`
  wOBA or FIP (from StatsAPI lines, so FanGraphs isn't needed), turned into WAR
  and faded by `war_scale`. Fit by `scripts/fit_in_season.py` into
  `data/validation/in_season_update.json` (fit 2008-2017, checked 2018-2025).
  - The updated rate beats both the preseason rate and this year's line alone
    in all 32 held-out cells.
  - Held-out WAR slopes (1 = right size): hitters 0.96-1.10 through +5;
    pitchers 0.90-1.09 through +2, then 0.79 / 0.66 / 0.49 at +3 / +4 / +5, so
    pitchers' later years still move too much.
  - Without the fade, shifts past +3 were too big (hitters ~0.8, pitchers
    ~0.5), because the shift assumes this year's playing time forever.
- **Limits.** Seasons were split at random, so within-season trends (velocity
  loss, an injury) aren't captured. An injured player's rest of season isn't
  cut. Prospects without an MLB line move only through their MiLB features.
- **Backup.** `scripts/backup_db.py`, run daily by `refresh.sh`, keeps 5 recent
  and 6 monthly private copies in `~/Diamond Projections backups` (or
  `DIAMOND_BACKUP_DIR`). Nothing goes to iCloud (user request). Never
  put the DB in a GitHub release (`scripts/snapshot_db.py` does): the repo is
  public and the DB holds FanGraphs data.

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
- The legacy prospect calculator `value_projection` ($10M/WAR) had no
  callers and was deleted 2026-12-16.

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
stays traceable. With `--from-dir`, `as_of` is the saved page's file date
(fixed 2026-11-15; it used to be the ingest date, which hid moves made
between saving and ingesting).

**Roster moves: MLB transactions feed (2026-11-15).** Contract dollars
come from saved pages, but orgs and statuses now follow offseason moves.
- **Ingest.** `transaction_ingest.py` + `diamond ingest-transactions` pull
  StatsAPI `/transactions` (free; the same endpoint as the IL ingest) into
  `transactions`. Alembic `e4a6c8d0f2b5`.
  - The key is (tx id, player): one multi-player trade is one transaction id.
  - `to_org`/`from_org` are resolved to the parent MLB club at ingest
    (`/teams` `parentOrgId`). Winter-league teams resolve to null and are
    ignored.
  - Incremental: from a week before the newest stored move, or Sept 1 when
    empty. It is a daily step in `refresh.sh` (non-fatal).
  - 2026-11-15: 8,997 moves since Sept 1, 5,471 involving an MLB
    organization.
- **Applied in the snapshot** (`latest_moves`, one move per player since
  Sept 1, applied only if newer than his saved payroll page):
  - Signed: org = the new club. A minor-league deal → `minor_league`; an MLB
    deal by a free agent → `guaranteed`, with terms not ingested and surplus
    at the market-price assumption (0).
  - Trade, waiver claim, 40-man selection or purchase, outright: org = the
    destination's parent club. A player with no saved contract row who was
    a free agent becomes `pre_arb` (<3 service years) or `arb`, and his
    surplus uses the modeled control schedule from his service time (until
    2026-11-15 it was costed like a free agent's, $0).
  - Released or elected free agency: `free_agent`, no org, empty contract.
  - Retired: dropped from the rankings (`population_exclusions.retired`),
    in addition to the `presumed_retired` proxy.
  - `detail_json.latest_move` = {date, description}; the panel shows a
    "Latest move" row.
- **Stale payroll pages.** `diamond contracts-stale` lists the clubs with
  an MLB-relevant move dated after their page's `as_of`: MLB-deal
  signings, trades, claims, 40-man adds, and releases, elections or
  retirements of players on a page. Minor-league deals and minor-league
  releases don't count. The daily refresh prints it, and on Mondays raises
  a macOS notification listing the pages to re-save. On 2026-11-15 all 30
  were current (every move since Nov 12 was minor-league).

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
- **Super Two (inferred 2026-11-15).** For modeled players,
  `value.is_super_two`: service of 2.130 or more but under 3 years after the
  season gives a 4th arb year (`SUPER_TWO_CUTOFF`; the real cutoff has
  ranged 2.115-2.140). The modeled schedule also catches players who will
  cross into the band: 1.140 (1 year 140 days) reaches 2.140 after a season (fixed
  2026-12-16; before, only players already in the band got it). The 86-days-in-the-prior-season rule isn't checked.
  Payroll-page players already carry FG's own arb labels. Not inferred for
  prospects' future debuts: the draws use whole seasons, so a mid-season
  call-up who would become Super Two isn't modeled.
- The league minimum after 2026 carries forward the 2026 value
  ($780k), because the CBA expires Dec 2026.
- Not modeled: incentives (listed since 2026-12-07, not valued), cash owed from other clubs
  (`dataOtherPayments`), and the qualifying offer. The QO is left out on
  purpose: it changes what a signing club gives up (a draft pick) and what
  the old club gets back. Surplus here is a player's value to his current
  club over controlled seasons, and FA seasons are priced at market (0).
- **Deferred money (added 2026-11-15).** The ingest keeps FG's per-season
  `TotalCBTHit` (`contracts.cbt_hit`, the luxury-tax charge, which prices
  deferrals at present value) and the deferral note (`contracts.deferral_note`,
  FG's `LongContractSummaryPayrollNote` when either payroll note mentions a
  deferral). Alembic `d2f4a6c8e0b3`.
  - For a guaranteed season of a deal with a deferral note, surplus costs the
    CBT hit instead of the cash salary. Example: Ohtani, $46.1M present value
    vs $70M cash per season. `ContractYear.nominal_salary` keeps the cash
    figure.
  - The CBT hit spreads the deal's present value evenly over its years, so
    it is an approximation of each season's own cost.
  - The contract body lists it: `deferrals` (the note) and
    `guaranteed_remaining_pv_m`. `guaranteed_remaining_m` and `aav_m` stay
    nominal. The detail panel shows a "Deferred" row with the note and the
    remaining present value.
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
  the gzipped DB went from ~24 MB to ~49 MB). It is a non-fatal step in both `refresh.sh`
  modes.
- Small additive hooks in Phase 1/3 code:
  - `MLBCompModel.project` also returns `played_samples`.
  - `build_mlb_pool(min_anchor_vol=)` builds query rows for low-volume
    players.
  - `SurplusResult.samples_m` holds per-draw totals.

**Population** (main DB, as-of 2026-11-12): **13,124 players**.
- By status: 11,793 prospect, 1,093 mlb, 238 vet.
- By model source: 11,299 prospect, 1,651 mlb, 174 blend.
- Inputs: the prospect population (11,926 players,
  `app_data.prospect_population`) ∪ every player with an FG MLB season in
  2025-26 ∪ every player with a `contracts` row.
- **Tier pipeline retired (2026-12-16).** The population used to come from
  `prebuild-prospects`, which ran the whole tier model (comp → GBM → Platt →
  FV prior) on every prospect daily (~5-6 min awake) and stored
  `cached_prospects_table`; the snapshot read only the rows, `player_type`
  and `latest_age`. `prospect_population` applies the same filters to the
  feature tables directly: on 2026-12-16 it gave the same 11,926 players,
  types and ages as the stored table. Removed with it: `calibrate.py`,
  `ensemble.py`, the tier half of `validate.py` (`validate_model`, the e2e /
  stratified runs and knob sweeps; the walk-forward cohort helpers stay for
  `validate_trajectory`), `app_data`'s projection and prebuilt-table code,
  `model.py`'s save/load, `predict_prospects`, `headline` and odds history,
  the CLI commands `train-comp-models`, `predict`, `fit-ensemble`,
  `fit-calibration`, `prebuild-prospects` and `validate`, four tier sweep
  scripts, and the six `data/models/*.pkl` files (32 MB). The
  `scikit-learn<1.9` cap existed only to unpickle those GBMs. `/meta`
  `pool.n_prospect_rows` now counts the live production pool, not the May
  2026 pickles. `CompModel.project` still computes tier probabilities nobody
  reads; `prospect_war` uses only its comps.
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
  - **Level.** The draws are scaled (`Corrections.apply_prospect`,
    `trajectory.prospect_scale`; a tilt until 2026-11-15, see "Prospect
    p10-p90 ranges" below) so their 7-yr mean hits a linear stack: intercept + comp × the comps'
    7-yr mean + gbm × the regressor's prediction. The stack is fit in
    `validate_trajectory`; production pools all four cohorts.
    - Hitters: −0.14 + 0.91·comp + 0.19·gbm.
    - Pitchers: −0.07 + 0.45·comp + 0.31·gbm.
  - **Production pool.** Drafts 1995 … newest − 10, fit at snapshot time
    in seconds.
  - **Tilt floor (removed with the tilt, 2026-11-15).** The tilt kept an
    effective sample of at least 50 of 1,000 draws. Without it, a prospect
    whose comps almost never reached MLB had every draw collapse onto one
    outlier comp (Anderson Rivera, DSL: p10 = p50 = p90 = 19.3 RoC).
    Scaling can't collapse draws, and leaves near-zero means alone.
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
- **Speed, position and tool grades (2026-11-16), prompted by Mike Sirota**
  (RoC rank 549 while public lists rank him highly). Hitters, four cohorts,
  each scored with the stack fit on the others (7-yr RMSE / ρ):
  - Current: 2.2121 / 0.126.
  - **+ speed** (`sb_rate` = SB per time on first, `sb_success`; comp weights
    1.0 / 0.5, also GBM features): 2.2051 / 0.128, lower RMSE in all four
    cohorts. **Shipped** (model 4.2.0; production report 2.210 → 2.200).
  - + position weights (1.0 each): 2.2084, two cohorts better and two worse.
    Not shipped. Note: the zero weights were justified by the old tier
    pipeline's per-position calibrator, which no longer exists.
  - + tool grades (hit/raw/spd/fld/game, no FV): 2.2026 with position and
    speed, but rejected: grades exist for only ~40-70 players per draft year
    from 2011 (none earlier, against a 1995-2016 pool), and most come from
    2017-18 boards, i.e. after the 2013-16 draftees developed (leakage).
  - Sirota-like hitters (signed at 21+, AA or higher, top 10% of
    age-adjusted MiLBe wOBA; n=1,336): projected 3.26 vs 3.09 realized
    7-yr WAR under the current model; no variant moved them. The model is
    calibrated for that profile.
  - Sirota himself: our FG grades (spring 2026 board) are FV 40, raw 55,
    speed 60, field 50, hit 40, so grades would lower him. His GBM
    prediction saturates: his age-adjusted MiLBe wOBA (.322) is past the
    pool's 90th percentile, where the trees are flat (2.6 career WAR either
    way). An extrapolating term was suggested, not tested.
- **Pitcher comp search: tuned, no change (2026-11-15).** The pitcher stack
  leans on the regressor (comp 0.44 vs hitters 0.91), so k and the
  similarity power were swept on the four cohorts: k = 30/100/200, power
  1/2/4. Stack 7-yr RMSE stays within 1.583-1.592, and comp-mean ρ within
  0.144-0.150. The current k=100, power 2 is as good as any. The low comp
  weight reflects noisy pitcher outcomes, not a mistuned search.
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
  - **`p_active` calibrated (2026-11-15).** The MLB model's chance of
    playing ran high: year 3 was 0.687 projected vs 0.639 realized for
    hitters, and 0.639 vs 0.607 for pitchers.
    - Fix: `Corrections.mlb_p_active`, one isotonic curve per (age bucket ×
      offset group), from projected share of played draws to the realized
      share. `apply_mlb` trims a random subset of played draws to a missed
      season (0 WAR) before the WAR rescale. WAR targets are taken from the
      untrimmed means, so WAR calibration is unchanged.
    - Walk-forward (years ≥3 apart): year-3 0.633 vs 0.639 hitters, 0.601 vs
      0.607 pitchers.
    - Band coverage and RMSE move by ≤0.01. This corrects the served
      `p_active`; it is not an accuracy gain.
    - It never adds playing time.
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

**Chance of a 2+ WAR career (prospects, 2026-11-15).** `detail_json.p_war2`
is the share of a prospect's simulated careers with ≥2 RoC fWAR (the old
"MLBer" bar), calibrated by an isotonic curve (`Corrections.p_war2`).
- **Why.** It replaces the tier classifier's P(MLBer) with a number read off
  the same draws as everything else.
- **Walk-forward** (four prospect cohorts, each scored with the curve fit on
  the others; outcomes over each cohort's observed 7-14 seasons):
  - AUC 0.90-0.93 for hitters and 0.87-0.90 for pitchers. That matches the
    tier model's P(MLBer) AUC.
  - The raw share ran optimistic mid-range (hitters: predicted 0.14 →
    realized 0.08), which the curve fixes.
- **Shown** for `status = prospect` only, as "2+ WAR career: N% chance".

**Prospect p10-p90 ranges: level set by scaling, not tilting (2026-11-15).**
- **Problem.** The exponential tilt reached the stack's level by
  reweighting draws toward high 7-yr sums, which thinned out the near-zero
  (bust) draws. For the top 5% by projection, 16.1% of hitters (13.4% of
  pitchers) realized below their 7-yr p10, against a 10% target.
- **Fix** (`trajectory.prospect_scale`). Every draw is multiplied by
  target ÷ the draws' 7-yr mean, capped at 4× (`PROSPECT_MAX_SCALE`; binds
  for ~6% of the top 5%). The share of zero draws is unchanged. When the
  target is ≤ 0 or the mean is ≤ 0.05, the draws stay as they are: pulling
  those toward the stack's negative intercept gave a 7-yr mean of −0.01 vs
  +0.03 realized for the bottom 80%.
- **Walk-forward** (four prospect cohorts, each scored with the stack fit
  on the others), tilt → scale:
  - Top 5% below p10: hitters 16.1% → 11.7%, pitchers 13.4% → 11.9%.
    Lower in all 8 cohort × type cells. Above p90: 9.5% → 8.1% (hitters).
  - 7-yr RMSE: hitters 2.225 → 2.212, pitchers 1.579 → 1.576. Next-3
    RMSE: 1.011 → 1.001 and 0.752 → 0.745. Both lower in all 8 cells.
  - A partial tilt plus scaling (tilt share 25-75%) and a scale-then-tilt
    hybrid were in between.
  - Production report: hitter 7-yr RMSE 2.220 → 2.210 (ρ 0.118 → 0.125);
    pitchers 1.570 either way. The 2+ WAR AUC is 0.917 (hitters, was 0.918)
    and 0.882 (pitchers, was 0.888).

**Prospect projections past year 7 (checked 2026-11-15; no change).**
- **Validation shortfall.** In validation the post-year-7 share of 12-14-yr
  WAR is projected at 6-18% vs 26-29% realized. The top 1% of hitters at
  as-of 2014 projected 14.6 vs 19.2 realized over 12 years.
- **Censoring artifact.** At as-of 2012/2014, comps' careers are observed only
  through 2012/2014. Years 10-14 are hot-decked from the few 1995-96 drafts
  observed that far, and leftovers are 0.
- **Production.** Production prospects get 34-46% of RoC after year 7
  (comps observed through 2026), so the shortfall does not carry over.
- **Limit.** Nothing past ~14 seasons is validated.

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
- **Statcast coverage.** Hitter Statcast covers about 80%. Pitcher Statcast
  covered 25% of pool rows until 2026-11-15: the Savant pull's `min=100`
  batters-faced floor kept only ~130 pitchers a season (mostly starters).
  The `players` join lost nothing. The floor is now 25 (~500 pitchers a
  season, 89% of pool rows, 2015-2026), and the pitcher Statcast weight
  went 0.8 → 2.0.
  - Raw next-3 over as-of 2016-2022 (six cohorts): RMSE 2.206 → 2.198,
    better in 5 of 6. Wider data at the old weight changed nothing (2.207).
    Weight 4.0 cut RMSE further only through bias, and lost ρ.
  - After the per-season corrections (as-of 2010-2023): pitcher next-3
    RMSE 2.371 → 2.361, ρ 0.555 → 0.558. Of the six Statcast-era cohorts,
    2018/19/22/23 improve (2023: 2.198 → 2.143) and 2016/21 are slightly
    worse. 2016's 10-yr RMSE is worse (5.270 → 5.318). A modest gain.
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
- **Injury-shortened seasons (hitters, 2026-11-15).** Prompted by Soto (2026: 3.1 WAR in
  482 PA, 53 days on the IL), whose projection looked harsh.
  - **The bias.** Good hitters (top third of prior WAR rate, 500+ PA in the prior
    seasons) whose anchor season fell short of their usual playing time were
    under-projected by about 1 next-3 WAR. Bias −1.05 over n=45, as-of
    2012-2021. Full-season regulars were unbiased (+0.13).
  - **The cause.** Marcel's anchor level uses playing time `0.5·PA_y0 + 0.1·PA_y-1
    + 200`, so one injured season cuts the level about 18%.
  - **Fix: `usual_pt`.** When a hitter spent ≥15 days on an MLB injured list in the
    anchor season, the anchor uses his usual PA (mean of the prior two) instead
    of PA_y0 (`DEFAULT_USUAL_PT_MIN_IL`). This applies to the query and the
    comps alike.
  - **Results** (as-of 2012-2021):
    - Good shortened-season hitters: bias −1.05 → +0.15, RMSE 4.28 → 3.84.
    - All hitters' next-3 RMSE: 3.129 → 3.122.
    - After the refit corrections, hitters' next-3 RMSE is 3.099 → 3.092
      overall, and 2.672 → 2.637 for ages 30-33.
  - **Why gated.** Ungated, it lifted benched or declining hitters too: bias +0.42
    on shortened seasons with no IL time, vs +0.22 gated.
  - **Rejected.**
    - A "playing-time drop" comp feature, which made the bias slightly
      worse.
    - Gates at 30 or 45 days, which were close but slightly worse.
  - **Pitchers: no change.** The usual-PT anchor over-projects good
    pitchers after a shortened season (+1.2), so it stays hitters-only.
  - **Pitcher injury recurrence: tested, no change (2026-11-15).** On the
    current model (no usual PT), with actual IL days, next-3 over as-of
    2011-2022 (n=6,167):
    - Good pitchers (top third of WAR rate) with ≥15 IL days in the anchor
      season: bias +0.31 (n=697), the same as good pitchers without (+0.29).
      That shared bias is the level effect the per-season curves remove.
    - Good pitchers whose innings fell below 70% of their usual *and* who
      were on the IL: +0.01 (n=189). Not over-projected.
    - IL history: by seasons with ≥30 IL days in the prior three, bias is
      +0.21 / −0.34 / +0.03 (0 / 1 / 2+), and its sign flips by year. By
      seasons with ≥30 days over four years, bias falls from +0.18 (none)
      to −0.02 (2+). ρ(residual, 4-yr IL days) = −0.02.
    - No recurrence signal to add.
  - **IL data.** `player_injuries.days_missed` is the IL type's nominal
    length, not real time: 10/15/60, plus 162 for the minors'
    "full-season injured list" from 2023. Its mean jumped from 12-13 days
    (2010-19) to 31-33 (2024+).
    - `transaction_ingest.mlb_il_days` rebuilds *actual* MLB IL days from
      placements and activations in the transactions feed, backfilled to
      2010 (782k rows). The median is a stable 30-41 days a season.
    - Examples: Trout 136 days (2021), Soto 53 (2026).
    - It feeds `il_days_y0` (the gate). Swapping it into the gated injury
      features did not help (hitters next-3 3.134 vs 3.129), so those keep
      the nominal days.
- **Relievers and 34+ hitters: tuned, no change (2026-11-15).** Next-3 on
  six as-of years (2012-2021):
  - **Relievers** (n=1,841). Role weight `sp_fraction` 2 → 5 or 10, and
    separate SP/RP comp pools. RP ρ stays within 0.364-0.377 and RP RMSE
    within 1.595-1.605; the per-year winner flips, and starters get
    slightly worse with split pools. Reliever ranking is limited by
    reliever volatility, not by role mixing.
  - **34+ hitters** (n=299). Age weight 3 → 6 or 10. Raw RMSE improves
    (1.835 → 1.736), but mostly through bias, which the age-bucket
    corrections already remove. After a held-out scale correction:
    1.723 (3) / 1.693 (6) / 1.722 (10), with ρ flat. Non-monotone and
    small, so the weight stays at 3.
- **Weaknesses.**
  - The raw comp model over-projects long-horizon WAR by +0.7 to +1.5
    over 10-14 seasons (hot-deck tails). **Corrected since 2026-11-13** by
    the per-season curves, which run to +11-20 seasons. Checked 2026-11-15:
    corrected 10-yr bias by as-of 2010/12/14/16 is hitters +0.96 / +0.54 /
    −0.19 / −0.33 and pitchers +0.14 / −0.02 / −0.28 / +0.02 (raw +1.86 /
    +1.35 / +0.96 / +0.85 and +0.57 / +0.40 / +0.19 / +0.42). What is left
    is drift by era (older cohorts over, newer under), which a fixed
    correction can't remove. The top 10% swings the same way (hitters +4.2
    at 2010 to −3.0 at 2016).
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
- **Projection Models** — the MLB comp model (kNN over MLB seasons) and the
  stats-only prospect WAR model (kNN comps + a WAR regressor). Both emit
  per-season WAR draws; the trajectory layer corrects, blends and summarizes
  them. (The old tier pipeline is in `docs/model-history.md`.)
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
- **November-February the daily run skips `ingest-stats`** (2026-11-15).
  With no games, the pull walked about 19.5k players for about 5 h and found
  nothing. `DIAMOND_FORCE_STATS=1` forces it.
- **Kept awake (2026-12-16).** `refresh.sh` re-runs itself under
  `caffeinate -i`. Before, the Mac idled into sleep mid-run: ~25 min of work
  took 2-4 h (the snapshot and API deploy landed 10-11:40 AM).
- **FanGraphs draft boards** 403 (Cloudflare) on every scripted request since
  2026-11. A 403 isn't retried, and one failed year skips the older boards.
- **Deploys:** the local `/deploy` skill (`.claude/skills/deploy/`,
  gitignored) holds the merge check → pull `main` → deploy → live check
  steps, including the stacked-PR check.
- **Logs.** Every run is also tee'd to stdout, which launchd appends to
  `data/logs/launchd_stdout.log`; that file had reached 2.2 GB. The script
  now trims the launchd logs to their last 5 MB once they pass 100 MB, and
  deletes dated `refresh_*.log` files after 30 days.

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
- **Retested on the stats-only prospect model (2026-11-15): still rejected.**
  - Same correction, applied to batting and FIP cells ≤3 seasons old, with
    ratios re-measured (`scripts/measure_factor_drift.py`, as-of
    2022-2025).
  - Scored on the four prospect cohorts, each year with the stack fit on the
    others. Off → corrected:
    - Hitters 7-yr RMSE 2.234 → 2.245, worse in all four years.
    - Pitchers 7-yr RMSE 1.583 → 1.587.
  - Top-pick quality is mixed: the hitters' top 1% realized 14.9 → 15.1
    (slightly better), the pitchers' top 5% 4.27 → 4.21 (slightly worse).
  - The new model's comps and WAR regressor are also fit on drifted
    current-season features, so it learns around the drift the same way the
    old one did.

---

## History: the tier-pipeline era (2026-04 → 2026-11-13)

Everything about the retired tier prospect model now lives in
[`docs/model-history.md`](docs/model-history.md), moved verbatim on
2026-11-15: Phase 3 (comp → GBM → Platt → FV prior), its walk-forward AUCs and
audits (Paths A/B, the per-stage audit, Tiers 1-8), the post-overhaul
improvement scan, and the old Roadmap (Waves 2-6). That pipeline no longer drives
any number on the site (see "Stats-only prospect WAR model" above), and its
code was removed on 2026-12-16. The history explains features and weights the
comp model still uses.

---

## Technical Conventions

- Python 3.11+. Black + Ruff. Tests: pytest (`-k 'not smoke'` is the fast
  suite, ~470 cases in seconds; the smoke tests take over an hour). Web:
  vitest + `tsc --noEmit` + eslint.
- `.env` for secrets; never commit API keys.
- Run via `PYTHONPATH=src .venv/bin/python ...` or installed `diamond` CLI.
- Model artifacts versioned semver-style; the snapshot stamps the version.

---

## Yearly rhythm (recurring)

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
