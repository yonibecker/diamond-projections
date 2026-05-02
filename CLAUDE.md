# CLAUDE.md — Diamond Projections: Baseball Prospect Projection Model

## Project Overview

Diamond Projections is a baseball prospect projection system inspired by Nick
Iacoban's [Watch the Stats](https://buymeacoffee.com/watchthestats) for hockey.
Where WTS uses NHLe to translate scoring across hockey leagues and predict NHL
outcomes, this project does the analog for baseball: translate minor-league
performance across levels (and selected international leagues) onto an
MLB-equivalent scale, then package projections as visual prospect cards and
sortable rankings.

**Scope.** Originally local-only (PNG/CSV outputs to disk); a Streamlit app
was added in Phase 6 for live filtered browsing. Public deployment is
optional and not yet shipped.

**Philosophy** mirrors WTS: transparent, data-driven projections with enough
underlying detail (comp lists, percentile bands) that the reader can draw
their own conclusions. The headline P(MLBer) is a summary; the comp list is
the model's actual output.

---

## Architecture

```
Data Pipeline → MiLBe Engine → Projection Model → Output (cards, rankings, app)
```

- **Data Pipeline** — scraping / API ingestion → cleaning → SQLite DB.
- **MiLBe Engine** — translate stats across levels using a network of
  player transitions (CJ Turtoro / WTS-style).
- **Projection Model** — k-NN comp model + GBM blend + isotonic calibration,
  outputs P(MLBer), P(Star), tier probs, projected career and peak WAR.
- **Output** — local PNG cards, CSV rankings, and a Streamlit app
  (`pages/welcome.py`, `pages/rankings.py`, `pages/organizations.py`,
  `pages/methodology.py`).

---

## Phase 1: Data Pipeline

### Data Sources

- **Stats:** Baseball Reference / FanGraphs (historical), MLB Stats API
  (`statsapi.mlb.com`) for live data, Baseball Savant (Statcast at MLB).
- **Prospect metadata:** FanGraphs prospect boards (FV grades, ETAs).
- **International (planned):** NPB, KBO, CPBL, LMB. Schema exists but
  tables empty as of 2026-05-01 — ingestion scheduled (see Roadmap).
- **Biometric / profile:** height, weight, age, hands, draft year/round/pick,
  signing bonus, position.

### Schema (core)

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

### Storage & Pipeline

- **DB:** SQLite at `data/diamond.db`.
- **Pipeline:** Python (pandas, httpx). `src/diamond_projections/ingest.py`
  is the main scrape/ingest entry; `cli.py` exposes commands.
- **Refresh:** `scripts/refresh.sh --daily` (in-season) and `--offseason`
  (full retrain). Scheduled via local launchd / cron.
- **Migrations:** Alembic, baseline `0d2b81f7d58b_baseline.py`.

---

## Phase 2: League Equivalency Engine (MiLBe)

### Concept

For every (league, year), estimate a multiplier that puts that league's
offensive (wOBA) or pitching (FIP, K%–BB%) production on the MLB scale.
Multipliers are fit jointly using a **network of player transitions**: a
player playing in two leagues in adjacent years constrains the ratio of
their factors. Chaining lets us reach leagues that don't directly feed
MLB (e.g. DSL → MLB).

### Methodology highlights

- **Park-neutralized** before MiLBe (`park_factors` table per team-year).
- **Survivorship-balanced.** Promotions outnumber demotions ~32:1 at
  Rookie→A; we weight the demotion direction so the symmetric fit
  isn't promotion-only. Capped at `DIRECTION_BALANCE_CAP = 5.0`.
- **Age-weighted.** Equation weights multiplied by Gaussian decay on
  age deviation from typical age at level (`AGE_WEIGHT_SIGMA = 4.0`).
- **Frozen for validation.** Production uses the full factor history;
  walk-forward uses an as-of-year freeze so no future leakage.
- **Two pitcher factor sets.** FIP-based and K/BB-based (FIP is HR-noisy
  at minor-league sample sizes; K/BB is denser and less HR-dominated).
  Both flow into pitcher comp distance.
- **Min sample floors:** 50 PA hitters, 25 IP pitchers.
- **Fallback flag.** Cells without enough cross-level transitions yet
  (typically all 2026 rows until ~July) carry
  `milbe_factor_is_fallback=True` so cards/projections can tag them as
  low-confidence.

### Level hierarchy

```
MLB > AAA > AA > A+ > A > Rookie (FCL/ACL) > DSL
NPB ≈ AAA-to-MLB    KBO ≈ AA-to-AAA    CPBL/LMB ≈ A+/AA
NCAA D1 ≈ A-to-A+ (draft-year context only)
```

### Outputs

- `league_season_factors` table — per (league, year, stat_type, version).
- `player_milbe_stats` — per-player translated wOBA/FIP/KBB.

---

## Phase 3: Prospect Projection Model

### Targets

- **P(MLBer)** — calibrated probability of 2+ career fWAR AND 500+ PA
  (or 200+ IP for pitchers).
- **P(Star)** — top ~15% career fWAR/PA rate among qualified MLBers,
  with a **maturity cohort cap** (only players debuting ≥10 years
  before `through_year` count toward the threshold) so young hot starts
  don't inflate the bar. Falls back to the full pool if the mature
  cohort < `_MIN_MATURE_COHORT` (20).
- **Continuous:** projected career fWAR, peak-season fWAR, role tier
  (Elite / All-Star / Starter / Platoon-Bench / Bust).

### Feature set (comp distance — see `model.py`)

- **MiLBe production:** `milbe_woba` (hitters) or `milbe_fip` + `milbe_kbb`
  (pitchers); plus YoY trajectory deltas.
- **Plate discipline:** K%, BB%, ISO, BABIP, HR rate (or HR/9 for pitchers).
- **Context:** age vs level, highest level rank, position group flags,
  is_starter (pitchers), is_international, height/weight.
- **Scouting:** `fg_fv` (20-80) is in distance with stage-decaying weight
  (1.8 at Draft+0 hitters → 0.5 at Draft+5+).
- **Statcast bonus** at MLB/AAA — bilaterally-gated (both prospect AND
  comp need values) so pre-2016 historical pool doesn't trigger impute
  artifacts. Hitter weight 0.30; pitcher weight 0.00.

### Architecture

- **Two CompModels** (hitter, pitcher), k-NN over historical pool.
- **GBM blend** at `comp_weight=0.4` — `predict_ensemble` in `ensemble.py`.
- **Calibration** — `TierCalibrator` (`calibrate.py`), conditional
  isotonic regression bucketed by `highest_level_rank` (4 buckets:
  ≤2 / 3-4 / 5 / 6).
- **Two-way exclusion.** Ohtani-types (`is_two_way`: ≥200 PA AND ≥50 IP)
  are excluded from the historical pool; `_TWO_WAY_MIN_PA` /
  `_TWO_WAY_MIN_IP` mirror between `features.py` and `outcomes.py`.
- **Replacement level varies by era** — `replacement_runs` scales with
  league wOBA / FIP relative to baselines (small effect, removes drift).

### Validation

Walk-forward, train ≤ 2015 with a 10-year maturity buffer, holdout
2016-2019. `validate.validate_model` operates on **raw comp output, not
the calibrator**, so the calibrator-side FV prior (Tier 5 #2) is
structurally invariant for the published AUCs.

---

## Phase 4: Prospect Cards & Visual Output

PNG cards rendered via matplotlib/Pillow contain: player headline (name,
position, age, org, level, draft year), MiLBe headline rates, P(MLBer)
and P(Star) gauges, projected role + career fWAR, top 3-5 historical
comps with similarity %, dev-stage trajectory sparkline, model version +
update date.

Cards write to `output/cards/<season>/<model_version>/`. Same payload
shape powers the Streamlit app's card-viewer panel via
`app_data.build_card_payload()` + `app_data.render_card_to_path()`,
cached per-(player_id, player_type).

Other outputs: ranking CSVs, draft board PDF, prospect-pool org CSV,
local watchlist YAML.

---

## Technical Conventions

- Python 3.11+. Black formatter, Ruff linter.
- Tests: pytest, 191 cases as of 2026-05-01.
- `.env` for secrets; never commit API keys.
- Run anything via `PYTHONPATH=src .venv/bin/python ...` or the
  installed `diamond` CLI.
- Streamlit: `PYTHONPATH=src .venv/bin/streamlit run app.py`.
- Model artifacts versioned semver-style; cards stamp the version that
  produced them so every output is traceable.

---

## State of the Model (as of 2026-05-01)

**Honest walk-forward AUC (raw comp output, train ≤ 2015, holdout 2016-2019):**

| metric                | hitter    | pitcher   |
|-----------------------|-----------|-----------|
| P(MLBer) AUC          | **0.871** | **0.887** |
| P(Star) AUC           | 0.938     | 0.919     |
| Career WAR RMSE       | 5.99      | 3.47      |

These are the published numbers. Anything claiming higher is leakage,
not signal. AUC ≈ 0.87 is at the realistic ceiling for prospect
projection given the fundamental noise (injuries, mechanical changes,
scheme fit invisible to stats).

**Active known limitations** (also surfaced on the Methodology page):

1. **NPB / KBO / CPBL / LMB players have no foreign-pro stats.** The
   `international_seasons` schema is empty. NPB veterans (Sasaki,
   Yamamoto, Murakami, Okamoto, Senga) appear with only their
   MLB-affiliate stints. Until ingestion lands (scheduled), the comp
   list is more informative than the headline for these prospects.
2. **High-end international amateurs** start their pro careers in
   bust-dominated populations (DSL/FCL). Partly mitigated by a
   hand-coded FV → outcome-rate prior (Tier 5 #2 below). Still
   imperfect — see Roadmap for the data backfill that unblocks a
   learned replacement.

---

## Audit History (Tiers 1-4, complete)

A 2026-04-22 methodology audit surfaced correctness, accuracy, and
infrastructure issues. Tiers 1-4 are all complete; the residual work
sits in Tier 5 below.

### Tier 1 — Correctness (shipped 2026-04-22)

The core fix was **factor freeze for walk-forward validation** plus
five smaller correctness items:
- Gate `label-outcomes` on completed seasons (`through_year` kwarg).
- 10-year maturity buffer on the validation pool.
- Separate outcome columns from feature columns
  (`OUTCOME_COLUMNS` single source of truth, `CompModel.fit` asserts
  no overlap).
- MiLBe factor freeze (`as_of_year` parameter on
  `compute-league-factors`; default in `validate_model`).
- Cohort cap on the Star threshold (mature debuts only).
- Survivorship-balanced direction weights in the MiLBe transition fit.

The freeze had asymmetric effects: hitter AUC dropped from a leaky
0.933 to an honest **0.882**; pitcher AUC actually *improved* to
**0.896** because pitcher factor changes post-2015 had been working
against holdout prediction. This established the honest-walk-forward
floor for everything that followed.

### Tier 2 — Accuracy upgrades (shipped 2026-04-30)

Seven items adding signal without changing the framework:
- Statcast in comp distance (hitter weight 0.30, pitcher 0.00 — every
  non-zero pitcher value cost AUC).
- Age-covariate weighting inside MiLBe transitions.
- YoY trajectory delta features (`*_delta` columns).
- Era-adjusted replacement runs.
- `AVG_AGE_AT_LEVEL` recomputed from data instead of hardcoded.
- Higher pitcher MiLBe sample floor (20 IP → 25 IP).
- K%–BB% as a second pitcher MiLBe factor (`milbe_kbb` alongside
  `milbe_fip`, both in `PITCHER_COMP_FEATURES`).

Net Tier 2: hitter MLBer AUC 0.882 → 0.896, hitter WAR RMSE -6.6%,
pitcher WAR RMSE -1.7%. Pitcher AUCs were essentially flat — the Tier
2 features helped point estimates more than ranking discrimination.

### Tier 3 — Coverage & robustness (shipped 2026-04-30)

- Two-way player exclusion from the historical pool (`is_two_way`
  flag on feature rows).
- Park-factor coverage audit + diagnostic (`park_factor_coverage_summary`).
- Pitcher level-rank weight 3.5 → 2.0 (deduplicates level signal
  already in `milbe_fip`; -0.62 WAR RMSE for -0.010 AUC trade).
  Hitter weight kept at 3.5 (apples-to-apples comp matching dominates).
- Auto-refresh calibrator on `--offseason` runs.
- `milbe_factor_is_fallback` flag on feature rows + log warning.
- `TierCalibrator._clip_count` instrumentation for `P(Star) > P(MLBer)`
  events.

Tier 3 net: hitter AUC softened slightly (two-way pool exclusion
drops a few informative rows), pitcher WAR RMSE improved 15%.

### Tier 4 — Infrastructure (shipped 2026-04-30)

Operational hardening with zero model impact:
- `DEFAULT_SEASON_END = 2026`.
- FanGraphs scraper retry/backoff + schema validation.
- launchd alerting via `osascript` on refresh failure.
- Alembic baseline migration.
- `refresh.sh` split into `--daily` (skips retrain) and `--offseason`
  (full retrain).
- `run_over_run_delta` defined as the most recent snapshot strictly
  before the LATEST snapshot's date for that player.

### 2026 in-season caveats

- `seasons` already has 2026 rows; all 2026 `league_season_factors`
  are `is_fallback=True` until same-year cross-level transitions
  accumulate (~July). Mid-season cards on these factors carry the
  fallback flag.
- Daily refresh skips `label-outcomes` / `train-comp-models` /
  `fit-calibration` — those are no-ops in-season.

---

## Tier 5 — Active model work

The audit's final tier surfaced a population-base-rate problem: many
consensus top-100 prospects sit at calibrated P(MLBer) ≈ 6%, the
international-amateur base rate. The calibrator is right at the
population level (most DSL kids never make MLB) but wrong for the
specific high-bonus, top-FV, or NPB-veteran prospects that consensus
cares about. Three items, all shaped by **data-coverage cliffs that
appeared during the audit**:

### #1 — NPB / KBO / foreign-pro head 🟡 (deferred to ingestion)

**Found:** the `international_seasons` /
`international_batting_stats` / `international_pitching_stats` /
`international_leagues` schema is entirely empty. NPB veterans
(Sasaki, Yamamoto, Murakami, Okamoto, Senga) show up in our system
with **only their MLB-affiliate stints** — no pre-MLB career visible
to the model.

**Affected population in current rookie-eligible view:** 11 Asian
foreign-pro veterans matching the tight filter (country ∈ {Japan,
Korea, Taiwan} AND `draft_year IS NULL` AND `dev_stage` ∈ {Draft+0,
Draft+1} AND highest_level ∈ {AAA, MLB} AND age ≥ 22). Marquee
examples: Sasaki (6.1% MLBer), Murakami (26.5%), Okamoto (4.4%).

**Historical transition cohort** if we tried to fit a learned prior:
95 Asian players with mature MLB outcomes (Japan 65 / Korea 12 /
Taiwan 18). Splitting by age tier (which is what actually drives
posting outcomes) leaves ~30/bin — too thin for confident hand-coded
numbers, and stacking another non-data-driven blend on top of the
FV prior (#2) was deemed compounding model debt for marginal benefit.

**Path forward** (in order):
1. Ingest NPB / KBO / CPBL / LMB stats (background agent scheduled).
2. Wire foreign-pro into the MiLBe factor pipeline (`milbe.py`) so
   their stats land in `player_milbe_stats` like minor-league seasons.
3. Revisit the model-head question — the comp model may be able to
   project these prospects naturally via the existing dev_stage k-NN
   once the data is there.

### #2 — High-end international amateur prior ✅ (shipped 2026-05-01, FV-only)

**Found:** historical pool has zero FV/bonus signal. Trout, Judge,
Correa, Bellinger, Mookie Betts all carry `signing_bonus = 0` (the
field was added later and back-populated as zero, not NULL). FV
grades aren't ingested for ≤2014 drafts. Per-bucket calibration on
either feature is therefore impossible — there's no historical
cohort to fit against.

**Shipped:** a hand-coded **FV → outcome-rate prior**, blended into
`TierCalibrator.transform_tier_probs` after isotonic calibration.
Stage-decaying weight: 0.45 at Draft+0 → 0.30 → 0.18 → 0.10 → 0.04 →
0.0 at Draft+5+. Numbers from FanGraphs published FV-outcome research
(FV 50 → P(MLBer)=0.58, P(Star)=0.18; FV 70 → 0.95/0.80). Linear
interpolation off-grid. Only fires when `fg_fv` is populated (~10% of
current prospects). Disable via `DIAMOND_FV_PRIOR=0`.

**Walk-forward AUC structurally invariant** — `validate_model`
operates on raw comp output, not the calibrator. Unit-tested in
`tests/test_calibrate_fv_prior.py` (27 cases lock in the prior table,
interpolation, env switch, blend math, Star ≤ MLBer clip).

**Surfacing-example impact:**

| Player           | dev_stage | FV  | Off P(MLBer) | On P(MLBer) | Off rank | On rank |
|------------------|-----------|-----|--------------|-------------|----------|---------|
| Felnin Celesten  | Draft+1   | 50  | 5.7%         | **21.4%**   | 1667     | **337** |
| Sebastian Walcott| Draft+2   | 50  | 26.2%        | 31.9%       | 349      | 247     |
| Tai Peete        | Draft+2   | 47  | 5.7%         | 13.4%       | 1249     | 580     |
| Josue De Paula   | Draft+3   | 55  | 5.7%         | 12.4%       | 1299     | 508     |
| Lazaro Montes    | Draft+3   | 45  | 5.7%         | 9.0%        | 1116     | 787     |

Late-stage / high-pro-stat prospects barely move (Roman Anthony
FV 55 / Draft+3: 92.9% → 90.8%). NPB veterans without FV (Sasaki,
Yamamoto): unchanged — that's #1.

**Limitations:** pure heuristic, not learned; no bonus axis (data
unavailable); coverage limited to whoever FG has graded. The bonus
backfill agent (scheduled) unblocks rebuilding this as a learned
per-bucket isotonic calibrator.

### #3 — Rookie-eligible vs strict-prospect filter ✅ (shipped 2026-05-01)

`app_data.py` exports `ROOKIE_PA_LIMIT=130` / `ROOKIE_IP_LIMIT=50`
(MLB rookie-rule limits) and `STRICT_PROSPECT_PA_LIMIT=50` /
`STRICT_PROSPECT_IP_LIMIT=20` (stricter "actual prospect" cut).
`build_prospects_table` attaches `is_rookie_eligible` and
`is_strict_prospect` boolean columns. Rankings + Organizations
sidebars use a 4-mode radio (All / Rookie-eligible / Actual
prospects / Custom thresholds); default is **Rookie-eligible**.
Welcome page surfaces both counts (8,571 rookie-eligible vs
8,475 strict-prospect on 8,778 total).

**Caveat:** the official MLB rule also caps rookies at 45 days on
the active 26-man roster (excl. September call-ups); we don't track
service days, so this is a PA/IP-only proxy. Affected population is
small.

---

## Phase 6: Streamlit App (shipped 2026-04-30)

`app.py` is the entry point; `st.navigation` defines four pages:
**Welcome** (default landing — quick stats, page overview, "how to
read"), **Rankings**, **Organizations**, **Methodology**. Data layer
is `src/diamond_projections/app_data.py`; reads from `data/diamond.db`
via the existing SQLAlchemy ORM.

**Rankings** is a two-row layout: top is a card viewer (player
selectbox → rendered PNG card on left, interactive widgets that
mirror the card on right). Bottom is a sortable, multi-row-selectable
prospects table. Selecting one row updates the card viewer; selecting
2-4 opens a side-by-side compare panel above the table. Sidebar holds
all filters (search, prospect scope, level/position/dev-stage, age,
draft year, org/country, quality thresholds, visible columns).
Selection persists across filter changes via `?player=ID&player=ID...`
query-param fallback.

**Organizations** has a league-wide farm-system table at the top
(restricted to the 30 MLB orgs via
`app_data.load_team_parent_map()`'s 232-team team→parent map cached
from MLB Stats API), then a single-team drilldown with optional
side-by-side org comparison.

**Methodology** is static markdown — explains MiLBe, the comp model,
tier thresholds, walk-forward AUCs (loaded from
`data/validation/walk_forward.md`), and the known data gaps from
Tier 5.

**Calibration parity invariant.** `_calibrated_project()` in
`app_data.py` is the single shared path used by the table builder,
single-player projection, and card-payload builder. It runs
GBM blend → tier-distribution reconciliation → isotonic calibration
+ FV prior. Cards and table cannot drift in the calibrated
probabilities they show.

**Pending** (Phase 6 milestone 8): public Streamlit Community Cloud
deploy + GitHub Action snapshot of `data/diamond.db` on each
`--offseason` refresh. ~1 week of work; only do it if you actually
want the audience.

---

## Phase 7: Visual Identity (planned)

### Logo

Cards currently footer-bar a "Diamond Projections" wordmark — readable
but generic. A real logo lifts the cards from "hobby project output"
to "publishable brand."

**Constraints:** card aesthetic is `#0d1f3d` navy + pink `#FF4D6A` +
mint `#4ADE80` + gold `#FBBF24`. Must read at the card footer's
~48 px height AND on a Streamlit page header. Single-color version
for PDFs. No external font dependency.

**Concepts:** stylized infield diamond with a trajectory arrow rising
out (Diamond + Projection pun); diamond gem outline that resolves
into an infield; clean DP monogram with a baseball seam motif.

**Deliverables:** SVG primary + PNG @ 1×/2×/3× for cards, favicon @
16/32/64. Drop into `data/images/logo/`. `cards.py` swaps the
wordmark for the logo. Streamlit app uses it in page header + favicon.

**Effort:** half a day DIY for passable, 1-2 days for polished, or
$50-500 commissioned. DIY is fine for a personal project.

### Card visual polish

Three small refinements noted but not actioned:
- **Low-confidence MiLBe badge** on cards built from fallback factors
  (data plumbing exists via `milbe_factor_is_fallback`; just needs a
  render hook in `cards.py`).
- **Two-way badge** for prospects with substantial PA + IP samples.
- **Production-bar legend** — the raw vs MiLBe-translated split is
  intuitive but only after you've seen a few cards.

---

## Roadmap

### Wave 1 — review the scheduled PRs (week of 2026-05-15)

Two background agents land their PRs that week. Both need eyes:
- **Bonus backfill** (fires 2026-05-15 17:00 UTC) — verifies historical
  drafts now carry real `Player.signing_bonus` values. Sanity-check
  marquee names (Trout / Judge / Bellinger) before merging.
- **NPB / KBO / CPBL / LMB ingestion** (fires 2026-05-15 19:00 UTC) —
  verifies `international_seasons` is populated. Sanity-check
  Darvish / Yamamoto / Senga / Choo / Hyun-Jin Ryu.

If either agent hits a dead end (paywall, schema change), that's a
"raise hand" moment — replan that piece before the next wave.

**First validation move once both PRs merge cleanly:** rerun
`validate` with the new data and **no other changes**. That's the
cleanest baseline against which to measure subsequent improvements,
and it tells you how much of the headroom was data vs. modeling.

### Wave 2 — post-data model work (the real Tier 5)

Once data lands, several pieces become learnable that we deliberately
didn't tackle as heuristics:

1. **Replace the hand-coded FV prior** with a learned per-bucket
   calibrator. With historical FV grades populated, fit isotonic
   curves per `(level_rank, fv_tier)` cell on the 2011-2015 holdout.
   If AUC improves, retire the heuristic in `calibrate.py`. If not,
   the heuristic was approximately right; tighten the numbers.
2. **Wire NPB / KBO / CPBL / LMB into `milbe.py`.** Add the foreign-pro
   leagues to the league set and let the network method fit
   equivalency factors directly from observed transitions (Darvish
   NPB→MLB, Hyun-Jin Ryu KBO→MLB, etc.). NPB veterans then get
   translated stats and the comp model can see them through the
   existing pipeline. The "separate model head" idea may turn out to
   be unnecessary.
3. **Add `signing_bonus_log` to comp distance** with stage-heavy
   weights at Draft+0/+1. Possible because the historical pool will
   carry real bonus signal.
4. **Re-run walk-forward, update CLAUDE.md** with the data-driven
   AUCs. Expect material movement on hitter side; pitcher side is
   already strong.

### Wave 3 — polish (anytime, 1-2 hour chunks)

Things that close loops from earlier work, no AUC impact:
- **Fallback-MiLBe badge** on cards (Phase 7, plumbing exists).
- **Two-way badge** on cards for Ohtani-types.
- **Production-bar legend** on cards.
- **NULL-league-stint fix.** College players with `league IS NULL`
  stints lose half their Draft+0 sample to the
  `Season.league.is_not(None)` filter in `build_hitter_features`.
  Surfaced via Jacob Krieg spot-check; affects any college prospect
  with a NULL-league stint.
- **Backfill `Season.org`** in the DB itself (the team→parent map is
  currently a runtime workaround in `app_data.load_team_parent_map`).

### Wave 4 — distribution (only if you want public)

Phase 6 milestone 8: Streamlit Community Cloud + GitHub Action that
snapshots `data/diamond.db` to a release artifact on each
`--offseason` refresh. ~1 week including domain, auth shape (or
no-auth), and DB freezing.

### Wave 5 — bigger bets (way out)

Genuinely new model components, not refinements:
- **Pitch-level data** — Stuff+, Trackman/Hawk-Eye at MiLB as
  available. Could move pitcher AUC meaningfully.
- **Defensive component** for hitters. DRS at AAA is usable; lower
  levels are too noisy.
- **Position-specific models.** Catchers and corner outfielders have
  very different career arc shapes.
- **Better aging curves** by position and level (open question #4).
- **Two-way player support in projections** — currently excluded from
  the comp pool. Becomes learnable once NPB data is in (Ohtani-class
  transitions).

### Yearly rhythm (recurring)

- **Each offseason** (Oct-Feb): full retrain via `refresh.sh
  --offseason`. Walk-forward re-validation. Top-100 rerender.
- **Mid-season** (~July): 2026 league factors stabilize, fallback
  flags clear, 2026 prospects come out of low-confidence.
- **Post-draft** (late July): ingest new draft class, regenerate
  cards.

---

## Open Questions

1. Does adding draft position (round/pick) as a feature help, or
   does it bake in scout consensus and create circular bias?
2. When does pitch-level data (Trackman/Hawk-Eye) become reliable
   enough at MiLB to justify ingestion?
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
| Levels translated         | ~20+ hockey leagues worldwide   | 7 MiLB levels + international (planned) |
| Primary predictor         | Scoring rate (P/GP)             | wOBA / FIP component rates         |
| Position split            | Forwards vs Defensemen          | Hitters vs Pitchers + position groups |
| Outcome definition        | 200 GP + positive WAR = NHLer   | 500 PA + 2 fWAR (or 200 IP + 2 fWAR) |
| Star definition           | Top 18.5% career WAR/GP         | Top ~15% career fWAR/PA rate       |
| Data richness             | Mostly scoring                  | Statcast EV/LA, Stuff+ at MLB+AAA  |
| Development path          | Linear (junior → pro)           | Structured levels (A → AAA → MLB)  |
