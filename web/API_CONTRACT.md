# Diamond Projections API — v1 contract

This is the contract between the Next.js front end (`web/`) and the Phase 4
FastAPI backend. The TypeScript mirror is `web/src/lib/types.ts`. The fixture
backend in `web/src/lib/fixture-api.ts` implements this contract in-process
and is the reference for filter, sort, and pagination semantics. When the
backend lands, `NEXT_PUBLIC_API_URL` points the UI at it with no other
changes.

## Conventions

- **Base URL.** Everything lives under a versioned prefix, e.g.
  `https://api.example.com/v1`. `NEXT_PUBLIC_API_URL` includes the prefix.
- **Format.** JSON, UTF-8, `snake_case` keys. Every field listed is always
  present. "nullable" means the value may be `null`, never that the key may
  be missing.
- **Units.** WAR is FanGraphs WAR (fWAR). Money is millions of USD, with an
  `_m` suffix (`surplus_m: 12.5` means $12.5M). Ages are decimal years at
  `as_of_date`, with 1 decimal place.
- **Bands.** Every projected quantity is a `Band` `{p10, p50, p90, mean}`
  with `p10 <= p50 <= p90`. The quantiles and the mean are taken over the
  player's simulated forward trajectory distribution. Quantiles of a sum are
  **not** the sum of the per-year quantiles, so the backend computes the bands
  on the summed draws. **`mean` is the headline number and the ranking
  metric** (since 2026-11-13). For a bust-or-star prospect the median sits
  near the bust outcome, so ranking by `p50` buried high-upside players. The
  means are what the walk-forward checks calibrate. `mean` is absent in older
  snapshots.
- **Ids.** Opaque strings. They are stable across snapshots for the same
  player. The front end puts them in URLs.
- **Lists in query strings.** Comma-separated (`position=SS,CF`). OR within a
  list, AND across parameters.
- **CORS.** Allow `GET` from the deployed UI origin and `http://localhost:3000`.
- **Caching.** Responses are immutable per snapshot. Send
  `Cache-Control: public, no-cache` (revalidate every request; an unchanged
  response is a 304) and an `ETag` keyed on the snapshot (id, build time,
  model version, as-of date) plus a server response revision. A `max-age`
  let browsers keep serving a superseded snapshot after a rebuild.
- **Errors.** Non-2xx responses carry
  `{"error": {"code": "...", "message": "...", "param": "..."}}`:
  - `404 not_found`: unknown player id.
  - `422 invalid_param`: bad enum value, `limit` out of range, `age_min > age_max`, and so on. `param` names the offending parameter.
  - `500 internal`.

## Definitions

| Term | Definition |
|---|---|
| **RoC fWAR** (`roc_war`) | Rest-of-career fWAR, from the season after `as_of_date` until retirement. While a season is being played it is the first season counted, for the share still to play (`/meta.season_progress.remaining`). |
| **Next-3-year fWAR** (`war_3yr`) | Σ fWAR over the next three seasons. During a season it is a rolling three seasons' worth of games: the rest of this one, the next two, and the matching share of the one after. |
| **Surplus** (`surplus_m`) | Σ projected fWAR × `war_dollar_rate_m` ($8M), minus the expected cost, over the **surplus horizon**. The horizon is the seasons the current club controls the player: through `guaranteed_through` for players on guaranteed deals, and through the season before `fa_eligible_season` for minor-league, pre-arb, and arb players. Expected cost is guaranteed salary plus projected pre-arb and arb salaries. Free agents have a horizon of zero, so `surplus_m = 0`. The exact salary model is owned by Phase 3 (contract ingest). The API only promises the fields in `SurplusBreakdown`. |
| **Status** | `prospect`: still rookie-eligible (< 130 MLB AB and < 50 MLB IP). `mlb`: not rookie-eligible, < 6.000 service years. `vet`: >= 6.000 service years. |
| **Contract status** | `minor_league`: not on a 40-man roster. `pre_arb`: 40-man, < 3.000 service, not Super Two. `arb`: arbitration-eligible, not on a multi-year deal. `guaranteed`: on a multi-year guaranteed MLB deal. `free_agent`: unsigned. |
| **Service time** | `{years, days, decimal, display}`. `display` is `"Y.DDD"` (172 days per year), and `decimal = years + days/172`. Service filters compare against `decimal`. |
| **Model source** | `prospect`: frozen prospect comp model. `mlb`: MLB comp model. `blend`: both, weighted by `mlb_model_weight` (0–1), which grows with MLB PA/IP. |
| **Ranks** | 1-based ranks over the **full, unfiltered** population under each sort key (descending). Filtering does not renumber them, so "#14 by surplus" means the same thing in every view. Ranks use each metric's `mean`. Ties are broken by `roc_war.mean`, then by `id`. |

---

## `GET /rankings`

Returns a filtered, sorted page of the ranked population.

### Query parameters

| Param | Type | Default | Notes |
|---|---|---|---|
| `position` | list of `Position` | all | `C 1B 2B 3B SS LF CF RF DH SP RP TWP`. Matches `position` exactly. `TWP` players also match `DH` and `SP`. |
| `player_type` | `hitter` \| `pitcher` | all | `TWP` matches both. |
| `age_min`, `age_max` | number | none | Inclusive bounds on decimal `age`. |
| `org` | list of string | all | Org abbreviations from `/filters`. `FA` matches `org: null`. |
| `status` | list of `Status` | all | |
| `service_min`, `service_max` | number | none | Inclusive bounds on `service_time.decimal`. |
| `contract` | list of `ContractStatus` | all | |
| `q` | string | none | Case- and accent-insensitive substring match on `name` (`"pena"` matches `"Peña"`). Trimmed. Empty means no filter. |
| `sort` | `roc_war` \| `war_3yr` \| `surplus` | `roc_war` | Sorts by that metric's `mean`. |
| `order` | `desc` \| `asc` | `desc` | |
| `limit` | int, 1–1000 | `200` | |
| `offset` | int, ≥ 0 | `0` | An offset past `total` returns `items: []`, not an error. |

Unknown parameters are ignored. Unknown enum values are `422`.

### Response: `RankingsResponse`

```jsonc
{
  "items": [RankingRow, ...],
  "total": 1342,        // rows matching filters, before limit/offset
  "limit": 200,
  "offset": 0,
  "sort": "roc_war",
  "order": "desc"
}
```

### `RankingRow`

| Field | Type | Notes |
|---|---|---|
| `id` | string | |
| `name` | string | Display name, with accents. |
| `position` | `Position` | Primary position. |
| `player_type` | `hitter` \| `pitcher` | Two-way players are routed by dominant volume (see CLAUDE.md). |
| `age` | number | Decimal, 1 dp. |
| `org` | string \| null | Parent MLB org abbreviation. null = free agent. |
| `level` | `Level` | `DSL CPX A A+ AA AAA MLB`. The current or most recent level. |
| `status` | `Status` | |
| `contract_status` | `ContractStatus` | |
| `service_time` | `ServiceTime` | |
| `ranks` | `{roc_war, war_3yr, surplus}` | See **Ranks**. |
| `rank_delta` | int \| null | Change in rank under the **active `sort`** since the previous snapshot. Positive means the player moved up. null means the player is new to the population. |
| `roc_war` | `Band` | |
| `war_3yr` | `Band` | |
| `surplus_m` | `Band` | Can be negative. |
| `model_source` | `ModelSource` | |
| `headshot_url` | string \| null | MLB CDN headshot (falls back to MLB's generic silhouette). null when the player has no MLBAM id. |
| `org_logo_url` | string \| null | MLB CDN team logo (SVG) for `org`. null for free agents. |

---

## `GET /players/{id}`

Header info plus the three metrics. Returns `404` for an unknown id.

### Response: `PlayerDetail`

Every `RankingRow` field (same values as in `/rankings`), plus:

| Field | Type | Notes |
|---|---|---|
| `bats` | `L` \| `R` \| `S` \| null | |
| `throws` | `L` \| `R` \| null | |
| `birth_date` | ISO date | |
| `height_in`, `weight_lb` | int \| null | |
| `draft` | `{year, round, pick}` \| null | null for undrafted and international signings. |
| `international` | bool | Signed as an international amateur. |
| `debut_season` | int \| null | First MLB season. |
| `career_war` | number | Career-to-date MLB fWAR. |
| `contract` | `Contract` | See below. |
| `surplus` | `SurplusBreakdown` | See below. |
| `mlb_model_weight` | number | 0–1. 0 when `model_source = prospect`, 1 when `mlb`. |
| `model_views` | `{prospect: ModelView, mlb: ModelView}` \| null | Each model's own projection, before weighting. Set only when both models projected the player (a prospect with MLB time); null otherwise and in snapshots built before 2026-11-13. `ModelView` = `{roc_war: Band, war_3yr: Band}`. |
| `two_way_sides` | `{hitting: ModelView, pitching: ModelView}` \| null | Two-way players only (a season in the last three with ≥100 PA and ≥20 IP; `position = TWP`): each side's own projection. The headline `roc_war`, `war_3yr`, `surplus_m` and trajectory are both sides added draw by draw, so they are not the sum of these bands' quantiles. Null otherwise and in older snapshots. |
| `latest_move` | `{date, description}` \| null | The player's latest roster move since Sept 1 of the season just played, from the MLB transactions feed (signing, trade, waiver claim, 40-man add, outright, release). A newer move than the saved payroll page also overrides `org` and `contract_status` (a release → `free_agent`; an MLB signing → `guaranteed`, terms not yet ingested). Retired players are dropped from the rankings. null if none. |
| `p_war2` | number \| null | Prospects only (`status = prospect`): calibrated chance of a 2+ fWAR career, 0–1. It is the share of the player's simulated careers that reach 2 WAR, recalibrated on walk-forward cohorts. null for other players and in older snapshots. |
| `season_to_date` | `{season, stat, volume, observed, expected, war_shift}` \| null | In season only: the player's MLB line so far (`stat` is `wOBA` or `FIP`, `volume` is PA or IP), the rate expected before the season, and the WAR per full season the difference moved his projection. null out of season and without an MLB line. |

`Contract`:

| Field | Type | Notes |
|---|---|---|
| `status` | `ContractStatus` | Same as the row's `contract_status`. |
| `guaranteed_remaining_m` | number | Remaining guaranteed salary from next season on. |
| `guaranteed_through` | int \| null | Last season of a guaranteed deal. |
| `aav_m` | number \| null | |
| `fa_eligible_season` | int \| null | null if already a free agent. |
| `options` | string[] | e.g. `["2029 club option $18M"]`. |
| `deferrals` | string \| null | FG's description of deferred money, e.g. "$68 million deferred annually, to be paid 10 years after the contract year". null when none; absent in older snapshots. |
| `incentives` | string \| null | FG's incentive terms, one line ("; "-joined). Listed only; surplus doesn't count them. Absent in older snapshots. |
| `guaranteed_remaining_pv_m` | number \| null | Present value of the remaining guarantee (the luxury-tax valuation of the deferrals). Set only for deals with deferrals; surplus uses it as the cost. `guaranteed_remaining_m` and `aav_m` stay nominal. |

`SurplusBreakdown`:

| Field | Type | Notes |
|---|---|---|
| `horizon_war` | `Band` | Projected fWAR inside the horizon. |
| `value_m` | `Band` | `horizon_war × war_dollar_rate_m`. |
| `cost_m` | number | Expected cost over the horizon. |
| `surplus_m` | `Band` | Equal to the row's `surplus_m`. |
| `horizon_through` | int | Last season counted. For free agents it is the as-of season, meaning an empty horizon. |
| `war_dollar_rate_m` | number | `8.0`. Echoed so the UI never hard-codes it. |

---

### `PlayerDetail` additions (2026-11-16; absent in older snapshots)

- `surplus.by_season[]`: `{season, status, decision, war, value_m, cost_m,
  surplus_m, cbt_m}` for contract players (empty otherwise). A
  "non-tendered" row carries the salary that tendering would have cost; it is
  informational, not counted.
- `rule5_eligible_season`: first December Rule 5 draft (approximate).
- `dist`: `{roc, war3, surplus_m}`, each 50 evenly spaced quantiles
  (1%..99%) of the simulated outcomes.
- `options` (2026-12-07): `{on_40man, used, left, optionable}` or null when
  the snapshot has no 40-man data. `on_40man` is MLB StatsAPI's current
  40-man roster. `used` lists the seasons with 20+ days on optional
  assignment (transactions since 2010); `left` = 3 − used, floored at 0 (no
  fourth option year). `optionable` is false with 5+ years of service (he
  must consent).

---

## `GET /players/{id}/trajectory`

Past actual MLB WAR by season, plus the projected per-season distribution.
Returns `404` for an unknown id.

```jsonc
{
  "player_id": "dp-0001",
  "past": [ { "season": 2024, "age": 22, "war": 3.1, "pa": 602, "ip": null }, ... ],
  "projected": [ { "season": 2027, "age": 25, "p10": 1.8, "p50": 4.2, "p90": 6.5, "mean": 4.1, "p_active": 0.97 }, ... ]
}
```

- `past` lists MLB seasons only, in ascending order. It is empty for prospects without MLB time. `war` is summed across teams. `pa` is null for pitchers, and `ip` is null for hitters (two-way players get both).
- `projected` starts at the season after `as_of_date` and is ascending. It ends at age 42, or earlier once p50 and p90 both round to 0.0. Per-season bands are marginal quantiles plus the marginal mean (the chart's line). They include zero-WAR (inactive) draws, which is why `p10` is often 0 late in a career. `p_active` is the share of draws with any MLB playing time.
- Season `age` is the baseball season age (age on June 30), as an int.

---

## `GET /players/{id}/comps`

The player's nearest historical neighbours. Returns `404` for an unknown id.

| Param | Type | Default |
|---|---|---|
| `limit` | int, 1–30 | `10` |

```jsonc
{
  "player_id": "dp-0001",
  "model_source": "mlb",
  "k": 30,
  "comps": [
    {
      "comp_id": "hist-123",
      "name": "…",
      "debut_season": 2014,
      "final_season": null,
      "match_age": 24,
      "match_season": 2018,
      "outcome_war": 38.4,
      "outcome_censored": true,
      "similarity": 0.94,
      "weight": 0.061
    }
  ]
}
```

- Sorted by `similarity`, descending.
- `outcome_war` is the fWAR the comp produced **after** the matched point.
  This is the quantity the comp model aggregates. For prospect-model comps,
  the matched point is the comp's matching dev stage.
- `outcome_censored` is true when the comp is still active, so the outcome is a lower bound.
- `weight` is the comp's normalised kNN weight over all `k` neighbours. The models
  match player-seasons; each player is listed once, at his most similar season,
  with the weights of all his matches added up.
- For `blend` players, the list comes from whichever model carries more weight. Ties go to `mlb`.

---

## `GET /players/{id}/history`

How the player's headline numbers moved across snapshots, oldest first.
A point is stored only when the player is new, the model version changed,
or a mean moved by at least 0.1 WAR (RoC or next-3) or $0.5M (surplus), so
consecutive points always differ. Fixture snapshots have one point.

```jsonc
{
  "player_id": "m592450",
  "points": [
    {
      "as_of_date": "2026-11-15",
      "model_version": "4.1.0",
      "roc_war": 18.7,          // means at that snapshot
      "war_3yr": 12.0,
      "surplus_m": -69.0,
      "ranks": { "roc_war": 32, "war_3yr": 20, "surplus": 13010 },
      "org": "NYY",
      "contract_status": "guaranteed"
    }
  ]
}
```

404 `not_found` when the player is not in the current snapshot.

---

## `GET /players/{id}/stats`

Career stat lines, one per season and level, newest season first and highest
level first within a season. `404` for an unknown id; empty lists when there
are none (or the snapshot predates them).

```jsonc
{
  "player_id": "m677951",
  "batting": [ { "year": 2024, "level": "MLB", "age": 24, "teams": ["Kansas City Royals"],
                 "pa": 709, "avg": 0.332, "obp": 0.389, "slg": 0.588, "hr": 32, "sb": 31, "cs": 12,
                 "bb_pct": 0.0804, "k_pct": 0.1495, "wrc_plus": 168, "war": 10.4, "mlb_eq": null } ],
  "pitching": [ { "year": 2025, "level": "AAA", "age": 23, "teams": ["Nashville Sounds"],
                  "g": 13, "gs": 12, "sv": 0, "ip": 63.1, "era": 2.13, "whip": 1.09, "k9": 11.4,
                  "bb9": 4.4, "hr9": 0.6, "fip": 2.92, "war": null, "mlb_eq": 3.61 } ]
}
```

- `level` is a `Level` or `College`. `ip` uses box-score thirds (63.1 = 63⅓).
- `wrc_plus` and `war` are MLB only (FanGraphs), null until a season's lines
  are ingested. `mlb_eq` is minors only: wOBA (batting) or FIP (pitching)
  translated to MLB, null under 20 PA / 10 IP. MLB seasons before 2005 have only FanGraphs' figures.
- A hitter's pitching appears only for seasons with 20+ IP, a pitcher's
  batting only with 100+ PA.

---

## `GET /teams`

Organization totals, one item per org in the current snapshot (free agents
excluded), sorted by `name`. Totals add means, so they are expected values.

```jsonc
{
  "next_season": 2027,                // first projected season
  "items": [
    {
      "org": "NYY",
      "name": "New York Yankees",
      "logo_url": "https://www.mlbstatic.com/team-logos/147.svg",
      "players": 350,                 // every ranked player in the org
      "roster_count": 22,             // contract_status pre_arb / arb / guaranteed
      "roster_war_next": 33.8,        // Σ roster players' mean WAR in next_season
      "roster_war_3yr": 84.8,         // Σ roster players' war_3yr.mean
      "surplus_m": 121.0,             // Σ every org player's surplus_m.mean
      "farm_roc_war": 64.8,           // top 30 prospects (status prospect, by roc_war.mean)
      "farm_surplus_m": 168.0,        //   … their summed surplus_m.mean
      "top_prospect": { "id": "m…", "name": "Dax Kilby", "roc_war_mean": 7.8 },  // or null
      "war_next_by_pos": { "C": 2.0, "SP": 13.5, ... },  // roster's next_season WAR by primary position
      "payroll": [ { "season": 2027, "cost_m": 260.2, "cbt_m": 256.8 }, ... ],  // next 5 seasons
      "forty_man_count": 38           // org players with options.on_40man; null without 40-man data
    }
  ],
  "cbt_thresholds_m": [244, 264, 284, 304]   // 2026 luxury-tax tiers, carried forward
}
```

`payroll` sums every org player's `surplus.by_season` rows whose `decision`
is paid (guaranteed, controlled, exercised, stays, or declined: the buyout).
`cbt_m` uses each row's `cbt_m`, else its `cost_m`.

Sums are rounded half-up to 1 decimal. Summation is in `id` order, so the
reference fixture backend and the API agree exactly.

---

## `GET /teams/{org}`

One club's page: its `/teams` summary, projected roster and top prospects.
`org` is case-insensitive; 404 `not_found` when no player has that org.

```jsonc
{
  "next_season": 2027,
  "decision_season": 2027,         // next_season, or the one after while next_season is being played
  "summary": { /* TeamSummary, as in /teams */ },
  "roster": [ { /* RankingRow */, "war_next": 4.3 }, ... ],   // war_next desc, then roc_war.mean desc, then id
  "prospects": [ { /* RankingRow */ }, ... ],                  // top 30 by roc_war.mean desc, then id
  "cbt_thresholds_m": [244, 264, 284, 304],
  "non_tender": [ { /* RankingRow */, "next": { "war": 0.7, "value_m": 5.6, "cost_m": 4.5, "decision": "controlled" } } ],
  "rule5": [ { /* RankingRow */, "rule5_eligible_season": 2025, "newly_eligible": false } ],
  "payroll_rows": [ { "id": "m…", "name": "…", "position": "LF", "contract_status": "guaranteed",
                      "seasons": { "2027": { "cost_m": 42.5, "cbt_m": 44.75, "status": "guaranteed", "decision": "guaranteed" } } } ],
  "forty_man": [ { /* RankingRow */, "war_next": 1.2, "options": { /* as on PlayerDetail */ } } ]
}
```

- `non_tender`: roster players whose `decision_season` row is an arb year with
  `decision` "non-tendered", or `cost_m` ≥ 0.8 × `value_m`. Worst margin
  (value − cost) first.
- `rule5`: players with `contract_status` minor_league, not protected, and
  `rule5_eligible_season` ≤ `decision_season` − 1. Top 25 by `roc_war.mean`.
  Protected = `options.on_40man`; in snapshots without `options`: MLB
  service, `level` MLB, or a 40-man selection as the latest move.
- `forty_man`: org players with `options.on_40man`. Out of options first
  (`left` 0 and `optionable`), then by `left` ascending, then `war_next`
  desc, then `id`; players who aren't `optionable` last.
- `payroll_rows`: every org player with a paid season in the next 5, by
  next-season cost desc. For a season being played, costs are the full
  season's (`surplus.by_season[].full_cost_m`; its `cost_m` is what is left).

---

## `GET /free-agents`

MLB free agents (`contract_status` free_agent, `status` mlb or vet), by
`war_3yr.mean` desc.

```jsonc
{
  "first_season": 2027,
  "war_dollar_rate_m": 8.0,
  "items": [
    { /* RankingRow */,
      "war_by_season": [3.7, 3.1, 2.4, 1.9, 1.5, 1.1],          // mean WAR, first 6 seasons
      "fair_contracts": [ { "years": 1, "war": 3.7, "aav_m": 29.6 }, ... ],  // Σ WAR × rate / years (WAR floored at 0)
      "market": { "wwar": 3.19, "aav_m": 23.7 }   // or null (below min_wwar, or no model)
    }
  ],
  "market_model": { "n_deals": 70, "first_seasons": [2019, 2027], "min_wwar": 0.5,
                    "intercept_m": 8.54, "per_war_m": 4.75 }   // or null
}
```

`market` (2026-12-07) is what free agents with his recent production have
signed for: `aav_m = intercept_m + per_war_m × wwar`, where `wwar` is his
5/4/3-weighted fWAR over the last three seasons (2020 prorated). The curve is
fit on the free-agent deals on the saved payroll pages, i.e. deals still
running into 2027 (deferred money at present value), with `wwar ≥ min_wwar`.
No length is estimated: those pages miss every deal that already ended, so
lengths in the sample run long.

`war_next` is the player's mean WAR in `next_season` (0 when not projected),
rounded half-up to 2 decimals. Rows carry `headshot_url` / `org_logo_url`
like `/rankings`.

---

## `GET /signals`

Buy-low / sell-high lists: players on a club (`status` mlb or vet) with
300+ PA or 60+ IP last season, by next-season mean WAR minus last season's
WAR. Top 25 each, biggest gap first.

```jsonc
{
  "last_season": 2026, "next_season": 2027,
  "buy_low":  [ { /* RankingRow */, "last_war": 1.9, "next_war": 4.0, "delta": 2.1, "last_pa": 512, "last_ip": null } ],
  "sell_high": [ ... ]   // delta < 0, most negative first
}
```

## `GET /available`

Waiver / DFA watch: players whose latest roster move since Sept 1 is a
designation for assignment, a release or a free-agency election, not
resolved since (claim, outright, signing, trade, selection), dated within
30 days of `as_of_date`. By `war_3yr.mean` desc.

```jsonc
{
  "since": "2026-10-17",
  "items": [ { /* RankingRow */, "availability": { "kind": "released", "date": "2026-11-02",
                                                    "description": "…", "from_org": "DET" } } ]
}
```

`/free-agents` rows also carry `last_org` (the club he left, from that
move), `qo_eligible` (one club all last season and never received a QO;
null when unknown) and `qo_history` (below).

`qo_history` (also in `PlayerDetail`, 2026-12-07): every qualifying offer the
player received, oldest first, as `{ "offseason": 2026, "club": "SEA",
"decision": "rejected" }`. `offseason` is the season just ended. Empty when
none; absent in older snapshots.

## `GET /decisions`

Contract decisions league-wide: every remaining club / player / mutual /
vesting option and opt-out on an org player (from `contract.options`), plus
next season's arbitration players the model non-tenders or whose expected
salary is ≥80% of their expected value. Sorted by season, then `id`, then
`kind`.

```jsonc
{
  "next_season": 2027, "war_dollar_rate_m": 8.0,
  "items": [ { /* RankingRow */, "season": 2028, "kind": "club_option",   // player_option | mutual_option | vesting_option | opt_out | arb
               "call": "declined",      // exercised | declined | moot | stays | walks | controlled | non-tendered
               "war": 1.2, "value_m": 9.6, "salary_m": 25.0, "buyout_m": 10.0,
               "margin_m": -15.4 } ]    // value − salary (club decides) or salary − value (player decides)
}
```

`call` is the surplus model's decision on that season's mean WAR. `moot`:
no modeled season (control ends earlier), so `war` / `value_m` /
`margin_m` are null. Opt-outs carry that season's salary and no buyout.

---

## `GET /draft-picks`

What a draft pick is worth to the club that makes it, for picks 1-80 (the
trade builder's picks). Every number is a realized outcome of players drafted
around that slot in `drafts` (inclusive), priced like a prospect's surplus:
fWAR × $8M over the modeled control years from his MLB debut, minus pre-arb
and arb pay, minus the slot's mean signing bonus in `bonus_drafts`
(`bonus_m`). A player who never reached MLB is 0 before the bonus.

```jsonc
{
  "drafts": [2005, 2015], "bonus_drafts": [2019, 2024], "data_through": 2026,
  "items": [ { "pick": 35, "n": 95, "bonus_m": 2.25, "p_mlb": 0.646,
               "surplus_m": Band, "roc_war": Band,   // realized career fWAR
               "war_3yr": Band,                       // fWAR in the 3 seasons after the draft
               "dist": Distribution } ]               // as on PlayerDetail
}
```

- The mean by pick is a fitted decreasing curve (`a·pick^−b + c`); the
  spread comes from a window of nearby picks (`n` players), with the
  positive outcomes scaled to that mean, so the bust share stays empirical.
- Items are in pick order. A snapshot built before 2026-12-07 has none:
  every top-level field is `null` and `items` is `[]`.

---

## `GET /filters`

Option lists for the filter UI. Counts are over the full population.

```jsonc
{
  "positions": [ { "value": "SS", "label": "SS", "count": 142, "player_type": "hitter" }, ... ],
  "orgs": [ { "value": "PIT", "label": "Pittsburgh Pirates", "count": 48 }, ..., { "value": "FA", "label": "Free agent", "count": 37 } ],
  "statuses": [ { "value": "prospect", "label": "Prospect", "count": 812 }, ... ],
  "contract_statuses": [ { "value": "pre_arb", "label": "Pre-arb", "count": 301 }, ... ],
  "age": { "min": 16.4, "max": 42.8 },
  "service": { "min": 0, "max": 17.112 }
}
```

`orgs` is sorted by label, with `FA` last. The other lists follow the enum
order in this document.

---

## `GET /meta`

```jsonc
{
  "api_version": "v1",
  "model_version": "3.0.0",
  "as_of_date": "2026-11-12",
  "generated_at": "2026-11-12T14:30:00Z",
  "war_dollar_rate_m": 8.0,
  "pool": { "first_debut_season": 1995, "last_debut_season": 2016, "n_mlb_rows": 41210, "n_prospect_rows": 18734 },
  "population": { "total": 9120, "prospect": 6402, "mlb": 1911, "vet": 807 },
  "validation": [ { "label": "RoC fWAR RMSE (MLB, walk-forward)", "value": null, "note": "Phase 1 pending" } ],
  "is_fixture": false,
  "data_updated_at": "2026-11-12T23:15:59Z",
  "data_sources": [ { "source": "FanGraphs MLB seasons", "updated_at": "2026-11-12T23:15:55Z" }, ... ],
  "season_progress": null           // in season: { "season": 2027, "remaining": 0.66, "records": { "NYM": [32, 23], ... } }
}
```

`data_sources[].updated_at` is the newest row timestamp in that source at
snapshot build time, i.e. when an ingest last brought new data, so a refresh
that changes nothing leaves it unchanged. It is null for an empty source.
`data_updated_at` is the newest of them. Both are null/empty for snapshots
built before 2026-11-12.

The `validation` entries render in the Methodology page's validation slots, in
order. A `value: null` renders as "pending".

---

## Front-end URL state (informative)

The Rankings page mirrors `/rankings` params in its own query string, using
the same names, so a shared URL reproduces the view:
`/?position=SS,2B&age_max=25&status=prospect&sort=surplus`. The UI also adds
`player=<id>` (selected row) and `compare=<id>,<id>[,…]` (2–4 ids). The
backend never sees those two.

Other pages: `/teams` (org totals), `/teams/<ORG>` (team page),
`/trade?t1=<ORG>&t2=<ORG>&a=<id>,…&b=<id>,…` (two teams and the players
each sends, up to 12 a side), `/free-agents`, `/market?tab=buy|sell|waivers`,
`/planner?team=<ORG>&out=…&in=…&sign=<id>~<years>~<aav>,…` and
`/extension?player=<id>[&tab=callup]` (the "Contracts" page).
URL updates use `history.replaceState`, so filtering, sorting and editing
a trade don't add browser-history entries.
The Rankings "Export CSV" button pages through `/rankings` with the current
filters and sort, 1,000 rows at a time.
