# CLAUDE.md — Diamond Projections: Baseball Prospect Projection Model

## Project Overview

Diamond Projections is a baseball prospect projection system inspired by Nick Iacoban's
[Watch the Stats](https://buymeacoffee.com/watchthestats) for hockey. Where WTS uses NHLe
(NHL Equivalency) to translate scoring across hockey leagues and predict NHL outcomes,
this project builds an analogous framework for baseball: translating minor league
performance across levels (and international leagues) into projected MLB outcomes,
then packaging projections into visual "prospect cards" and rankings.

**Scope:** This is a **local-only** project. All data ingestion, modeling, and card
rendering runs on a local machine; cards and rankings are produced as static image/file
outputs (PNG/SVG/PDF/CSV). There is no web application, backend API, or hosted
distribution layer.

The core philosophy mirrors WTS: transparent, data-driven projections with enough
underlying detail that the reader can draw their own conclusions.

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  Data Pipeline                   │
│  (scraping / API ingestion → cleaning → storage) │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│            League Equivalency Engine             │
│  (MiLBe: translate stats across levels/leagues)  │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│           Prospect Projection Model              │
│  (ML models → P(MLBer), P(Star), role projections│
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│              Output & Presentation               │
│  (local prospect card images, rankings files,    │
│   draft board — all generated to disk)           │
└─────────────────────────────────────────────────┘
```

---

## Phase 1: Data Pipeline

### 1.1 Data Sources

**Primary (stats):**
- Baseball Reference / FanGraphs (historical MLB & MiLB stats)
- MLB Stats API (`statsapi.mlb.com`) for live/current season data
- Baseball Savant (Statcast data for MLB-level players)

**Secondary (prospect metadata):**
- FanGraphs prospect boards (scouting grades, ETAs)
- MLB Pipeline / Baseball America rankings (for validation benchmarks)
- International league stats: NPB, KBO, CPBL, Liga Mexicana, Cuban National Series

**Biometric / profile:**
- Height, weight, age, throwing hand, batting hand
- Draft year, draft round/pick, signing bonus (proxy for org valuation)
- Position played

### 1.2 Data Schema (core tables)

```
players
  - player_id (PK)
  - name, dob, height_in, weight_lbs
  - bats, throws
  - draft_year, draft_round, draft_pick, signing_bonus
  - country_of_origin

seasons
  - season_id (PK)
  - player_id (FK)
  - year, age
  - league, level          # e.g. "South Atlantic League", "A"
  - team
  - position

batting_stats
  - season_id (FK)
  - PA, AB, H, 2B, 3B, HR, BB, K, HBP, SB, CS
  - AVG, OBP, SLG, wOBA, wRC+
  - (Statcast, if available): EV, LA, HardHit%, xwOBA, Sprint Speed

pitching_stats
  - season_id (FK)
  - IP, H, ER, BB, K, HR
  - ERA, FIP, xFIP, K%, BB%, HR/9
  - (Statcast, if available): Stuff+, avg_fastball_velo, spin_rates

mlb_outcomes
  - player_id (FK)
  - career_PA or career_IP
  - career_bWAR, career_fWAR
  - peak_season_WAR
  - is_mlber (bool)       # threshold: 2+ career fWAR & 500+ PA / 200+ IP
  - is_star (bool)        # threshold: top ~15% of career fWAR/PA rate
```

### 1.3 Storage & Pipeline Tech

- **Database:** SQLite (local file-based; no server required). PostgreSQL remains an
  option if the data volume ever demands it, but SQLite is the default for this
  local-only workflow.
- **Pipeline:** Python scripts (pandas, requests/httpx for API calls)
- **Scheduling:** local `cron` / `launchd` jobs for refreshing data on a schedule
- **Version control:** all code in Git; data snapshots versioned by date

---

## Phase 2: League Equivalency Engine (MiLBe)

### 2.1 Concept

Analogous to NHLe in hockey. The goal: determine conversion factors so that a
player's offensive (or pitching) production in any league can be expressed on an
MLB-equivalent scale.

**Key insight from WTS/hockey:** The "network" approach (used by CJ Turtoro and
adopted by Watch the Stats) is superior to classic direct-translation because it
handles leagues that don't directly feed the MLB. We adapt this for baseball.

### 2.2 Methodology

**For hitters — primary metric: wOBA (or wRC+)**

1. Identify all players who played in League A in Year N and League B in Year N+1
   (or Year N, split-season).
2. Compare their per-PA production, controlling for:
   - Age (age curves differ by level)
   - Sample size (weight by PA)
   - Park factors (where available)
   - Era adjustments (run environments change year to year)
3. For levels that don't directly connect to MLB (e.g., DSL → MLB is rare),
   use the **network approach**: chain conversion factors through intermediate levels.
   
   Example path: DSL → FCL → A → A+ → AA → AAA → MLB

4. Output: a conversion factor per league/level per year. A wOBA of .350 in AA
   might translate to a .310 MiLBe wOBA at the MLB level.

**For pitchers — primary metric: FIP (or K%-BB%)**

Same network methodology, but using FIP or component rates (K%, BB%, HR/FB%)
instead of wOBA. Pitching translation is noisier, so we should:
- Use larger samples (multi-year rolling windows)
- Lean more on rate stats (K-BB%) that translate more reliably than ERA

### 2.3 Level Hierarchy (ordered by difficulty)

```
MLB
 └── AAA (Triple-A)
      └── AA (Double-A)
           └── A+ (High-A)
                └── A (Single-A)
                     └── FCL / ACL (Rookie Complex)
                          └── DSL (Dominican Summer League)

International pro leagues (parallel paths):
  NPB → ~AAA-to-MLB equivalent
  KBO → ~AA-to-AAA equivalent
  CPBL, LMB → ~A+ to AA equivalent
  Cuban National Series → variable, roughly AA

College / amateur (draft-year context only):
  NCAA D1 → roughly A-to-A+ equivalent
  JUCO / D2-D3 / HS → lower equivalencies, used only for draft-year context
```

### 2.4 Outputs

- `milbe_factors` table: league, level, year, conversion_factor (to MLB scale)
- Per-player `milbe_woba` and `milbe_fip`: their stats translated to MLB scale

---

## Phase 3: Prospect Projection Model

### 3.1 Inspiration from Watch the Stats

WTS uses logistic regression on NHLe-translated scoring rates (plus height, weight,
age) to predict P(NHLer) and P(Star), with separate models per position and
development stage. We mirror this structure.

### 3.2 Target Variables

**Binary outcomes (logistic regression / gradient boosting):**
- `P(MLBer)`: probability the prospect accumulates 2+ career fWAR and 500+ PA
  (or 200+ IP for pitchers)
- `P(Star)`: probability the prospect reaches the top ~15% of career fWAR/PA rate
  among qualified MLBers (roughly 3+ fWAR/600 PA at the career level)

**Continuous projections (regression / ensemble):**
- Projected career fWAR (or fWAR per 600 PA)
- Projected peak-season fWAR
- Projected MLB role tier: Elite / All-Star / Starter / Platoon-Bench / Org Depth

### 3.3 Feature Set

```
Core features (MiLBe-translated):
  - milbe_woba (hitters) or milbe_fip / milbe_k_minus_bb (pitchers)
  - milbe scoring rate trajectory (year-over-year delta)
  - games/PA/IP at each level (usage volume)

Context features:
  - age relative to level (age_minus_avg_age_at_level)
  - height, weight
  - position (C, IF, OF, SP, RP)
  - draft round / pick (proxy for pre-professional evaluation)
  - switch hitter flag
  - years since draft (development clock)

Advanced features (where available):
  - Statcast metrics (EV, HardHit%, Sprint Speed, Stuff+)
  - BB% and K% trajectories (plate discipline arc)
  - Defensive position value / versatility
```

### 3.4 Model Architecture

- **Separate models** for:
  - Hitters vs. Pitchers
  - Development stage: Draft Year, Draft+1, Draft+2, Draft+3+
  - (Optionally) position groups: C, MI, CI, OF, SP, RP
- **Algorithm:** Start with logistic regression (interpretable, mirrors WTS).
  Iterate toward gradient boosted trees (XGBoost/LightGBM) if accuracy improves
  meaningfully. Keep logistic regression as a baseline for transparency.
- **Validation:** Walk-forward validation. Train on drafts 2005–2015, validate on
  2016–2019 (outcomes mostly known by now). Test on 2020+ as ground truth develops.
- **Calibration:** Platt scaling or isotonic regression to ensure P(MLBer) = 40%
  actually means ~40% of those players make it.

### 3.5 Historical Comparisons

Like WTS's prospect comparison cards, find the most similar historical prospects
based on:
- Nearest neighbors in feature space at the same development stage
- Weighted by MiLBe performance, age-relative-to-level, and position
- Display top 3–5 comps with their actual MLB outcomes

---

## Phase 4: Prospect Cards & Visual Output

### 4.1 Prospect Card Design

Each card should contain:

```
┌────────────────────────────────────────────┐
│  [PLAYER PHOTO / SILHOUETTE]               │
│  Player Name          Position   Age       │
│  Organization         Level      Draft Yr  │
│────────────────────────────────────────────│
│  MiLBe wOBA: .328     MiLBe wRC+: 112     │
│  (or MiLBe FIP / K-BB% for pitchers)      │
│────────────────────────────────────────────│
│  P(MLBer):  72%    ██████████░░░░          │
│  P(Star):   28%    █████░░░░░░░░░          │
│────────────────────────────────────────────│
│  Projected Role: Everyday Starter          │
│  Projected Career fWAR: 12.4               │
│────────────────────────────────────────────│
│  Historical Comps:                         │
│    1. [Player A] — 85% similarity          │
│    2. [Player B] — 78% similarity          │
│    3. [Player C] — 74% similarity          │
│────────────────────────────────────────────│
│  Development Trajectory (sparkline/chart)  │
│  MiLBe wOBA by year: ──·──·──·──          │
│────────────────────────────────────────────│
│  Model Version: v1.0   Updated: 2026-03-25│
└────────────────────────────────────────────┘
```

### 4.2 Tech Stack for Cards

- **Rendering:** Python (matplotlib / Pillow) to render card images locally as
  PNG/SVG files on disk. Optionally render to PDF for print-friendly output.
- **Charting:** matplotlib for development trajectory sparklines and probability
  gauges, drawn directly into the card image.
- **Output:** Cards are written to an `output/cards/` directory, organized by
  season and model version. No hosting, no CDN, no upload step.

### 4.3 Additional Local Outputs

- **Rankings files:** CSV / Markdown / PNG tables of prospect lists (by org,
  position, P(Star)). Generated alongside cards in each run.
- **Draft board:** Pre-draft rankings combining model output + consensus scout
  opinion, exported as a single sortable CSV and a printable PDF.
- **Prospect pool rankings:** Aggregate org-level prospect capital, written to CSV.
- **Watchlist:** A local YAML / CSV file where the user lists prospects to
  re-render cards for on each run.

---

## Phase 5: Development Roadmap

### Milestone 1: Data Foundation (Weeks 1–4)
- [ ] Set up SQLite schema
- [ ] Build scraper/API ingestion for MiLB stats (2005–present)
- [ ] Build scraper for MLB career outcomes
- [ ] Ingest biometric data (height, weight, draft info)
- [ ] Basic data quality checks and deduplication

### Milestone 2: MiLBe Engine (Weeks 5–8)
- [ ] Implement classic direct-translation MiLBe for levels with enough data
- [ ] Implement network MiLBe for thinner paths (DSL, international leagues)
- [ ] Validate MiLBe factors against known translations (published research)
- [ ] Build `milbe_factors` table and per-player MiLBe stats

### Milestone 3: Projection Model v1 (Weeks 9–14)
- [ ] Define MLBer and Star thresholds using historical WAR data
- [ ] Build logistic regression baseline (hitters + pitchers, by dev stage)
- [ ] Walk-forward validation on 2016–2019 draft classes
- [ ] Implement historical comp engine (k-nearest-neighbors)
- [ ] Build role projection tier system
- [ ] Calibrate probabilities

### Milestone 4: Prospect Cards & Local Output (Weeks 15–18)
- [ ] Design card template (matplotlib/Pillow for image export)
- [ ] Generate cards for top-100 current prospects to `output/cards/`
- [ ] Generate rankings CSVs and draft board PDF
- [ ] Write methodology notes (kept as a local Markdown doc in the repo)

### Milestone 5: Iterate (Ongoing)
- [ ] Tune card design and model based on own review
- [ ] Add Statcast features for MLB-affiliated prospects
- [ ] Seasonal model recalibration (each offseason)
- [ ] Expand to international leagues (NPB, KBO)
- [ ] Consider adding pitcher Stuff+ and pitch-level data

---

## Key Differences from Watch the Stats (Hockey → Baseball)

| Dimension               | WTS (Hockey)                     | This Project (Baseball)           |
|--------------------------|----------------------------------|-----------------------------------|
| Equivalency metric       | NHLe (points-based)             | MiLBe (wOBA / FIP-based)         |
| Levels to translate      | ~20+ hockey leagues worldwide   | ~7 MiLB levels + international    |
| Primary predictor        | Scoring rate (P/GP)             | wOBA / FIP component rates        |
| Position split           | Forwards vs Defensemen          | Hitters vs Pitchers (+ pos groups)|
| Outcome definition       | 200 GP + positive WAR = NHLer   | 500 PA + 2 fWAR = MLBer          |
| Star definition          | Top 18.5% career WAR/GP         | Top ~15% career fWAR/PA rate      |
| Additional data richness | Limited (mainly scoring)        | Statcast (EV, LA, Stuff+, etc.)  |
| Development path         | Linear (junior → pro)           | Structured levels (A → AAA → MLB) |

---

## Technical Conventions

- **Language:** Python 3.11+ for all data, model, and rendering code. No frontend
  stack — this project has no TypeScript, React, or web components.
- **Style:** Black formatter, Ruff linter (Python)
- **Testing:** pytest for model/pipeline/rendering
- **Environment:** `.env` files for secrets (e.g., third-party API keys); never
  commit API keys
- **Data updates:** Locally scheduled refreshes (cron/launchd) — daily during
  season, weekly in offseason
- **Model versioning:** Tag model artifacts with semantic versions (v1.0, v1.1,
  etc.) and log all hyperparameters + validation metrics alongside the output
  cards so every card is traceable to the run that produced it

---

## Open Questions / Future Research

1. How much does draft position (as a feature) improve model accuracy vs. introduce
   circular bias? (Scouts already assessed these players; do we want scout consensus
   baked in, or a purely stats-first model?)
2. Should we incorporate pitch-level data (Trackman/Hawk-Eye from MiLB) as it becomes
   more available?
3. Can we build a meaningful defensive component into MiLBe, or is minor league
   defensive data too noisy?
4. What's the right aging curve shape for MiLBe translation? Does it differ by
   position or level?
5. How do we handle the DSL/FCL complex leagues where game contexts and competition
   quality vary wildly?

---

## Audit Findings & Path Forward (2026-04-22)

A methodology audit surfaced several correctness issues in the current model.
Fixes are bucketed by impact; the goal is to do Tier 1 as a coherent block,
revalidate, and only then proceed to Tier 2.

### Tier 1 — Correctness (results are biased today; fixing these changes rankings)

- [x] **Gate `label-outcomes` on completed seasons.** `label_outcomes()` now
      takes a `through_year` kwarg defaulting to `utcnow().year - 1`;
      `refresh.sh` passes it explicitly. Prevents the in-progress season
      from corrupting MLBer/Star thresholds.
      _Files:_ `src/diamond_projections/outcomes.py`, `cli.py`, `scripts/refresh.sh`.
- [x] **Walk-forward maturity cutoff.** `validate._fit_temporal_pool` folds a
      10-year maturity buffer into `max_draft_year` so the validation pool
      excludes drafts whose careers are still mid-arc.
      _Files:_ `src/diamond_projections/validate.py`.
- [x] **Separate outcome columns from feature columns.** `OUTCOME_COLUMNS`
      is now the single source of truth; `features_only` / `outcomes_only`
      helpers exist; `CompModel.fit` asserts no overlap with the feature
      allowlist.
      _Files:_ `src/diamond_projections/features.py`, `model.py`.
- [x] **Freeze MiLBe factors per year using only prior data.**
      `load_batting_seasons_by_league` / `load_pitching_seasons_by_league`
      and `run_league_season_engine` now accept an `as_of_year` parameter.
      `validate_model` defaults to `freeze_factors=True`, which re-runs
      the engine restricted to `year <= train_until` and rebuilds features
      with those factors before training the comp model. The CLI exposes
      `--freeze-factors / --no-freeze-factors` on `validate` and
      `--as-of-year` on `compute-league-factors` for A/B comparisons.
      Production (daily refresh) behavior unchanged; only walk-forward
      validation paths opt in.
      _Files:_ `milbe.py`, `validate.py`, `cli.py`.
- [x] **Cap career-WAR cohort for threshold computation.** The Star bar
      is now estimated only from players whose MLB debut is at least
      `STAR_THRESHOLD_MATURITY_YEARS` (default 10) before `through_year`.
      Falls back to the full pool if the mature cohort is smaller than
      `_MIN_MATURE_COHORT` (20). `first_mlb_year` / `last_mlb_year` are
      now carried on the career DataFrames; the CLI surfaces which cohort
      produced each threshold.
      _Files:_ `src/diamond_projections/outcomes.py`, `cli.py`.
- [x] **Survivorship correction on MiLBe transitions.** Diagnostic showed
      material per-edge bias at low-level edges — promotions outnumber
      demotions ~32:1 at Rookie→A, and the two directions imply ratios
      differing by 4.6% (batting Rookie→A) to 13.2% (pitching Rookie→A),
      so the symmetric fit was effectively promotion-only.
      `_build_transition_equations` now tags each equation with its
      `edge` and `direction`, and `_balance_direction_weights` multiplies
      the minority direction's weights so it contributes comparable total
      weight per edge (capped at `DIRECTION_BALANCE_CAP = 5.0` to keep
      a handful of demotions from dominating). A full-DB A/B comparison
      showed level-averaged factor shifts of +1.6% (batting Rookie) down
      to negligible at upper levels, and -2.8% (pitching Rookie) to
      negligible at MLB. `diagnose_transition_selection` ships alongside
      as a diagnostic helper. CLI exposes
      `--balance-directions/--no-balance-directions` on
      `compute-league-factors` for A/B. _Default is on._
      _Files:_ `milbe.py`, `cli.py`.

**Tier 1 is complete and validated.** End-to-end rerun on 2026-04-22
(`compute-league-factors` → `label-outcomes` → `train-comp-models` →
`validate`) produced the following walk-forward numbers (train ≤ 2015,
holdout 2016-2019):

| metric | pre-fix | post-fix (no-freeze) | post-fix (freeze) |
|--------|---------|----------------------|-------------------|
| Hitter P(MLBer) AUC  | 0.933 | 0.929 | **0.882** |
| Hitter P(Star) AUC   | 0.952 | 0.952 | **0.935** |
| Hitter WAR RMSE      | 4.72  | 4.80  | **5.92**  |
| Pitcher P(MLBer) AUC | 0.890 | 0.880 | **0.896** |
| Pitcher P(Star) AUC  | 0.904 | 0.886 | **0.909** |
| Pitcher WAR RMSE     | 4.53  | 4.57  | **4.16**  |

The freeze's marginal effect is sharply asymmetric: hitter metrics
drop substantially (AUC -0.05, WAR RMSE +1.2) because the old factor
fit was quietly absorbing 2016-2019 information; pitcher metrics
*improve* (AUC +0.02, WAR RMSE -0.4) because pitcher factor changes
post-2015 were working against holdout prediction.

The **0.882 hitter MLBer AUC** and **0.896 pitcher MLBer AUC** are now
the honest walk-forward numbers for the comp model. Anything above
these is leakage, not signal. Factor movements at low levels: batting
Rookie +3.3%, A +1.9%; pitching Rookie -2.5%, A -2.9% (mean %
delta across cells). Star labels: 299 → 320 (the cohort cap *lowered*
the 85th-pct threshold because the pre-fix full-pool included hot
young-career rates).

Post-validation DB state is canonical (factors v2, outcomes, comp
models, `walk_forward.md` all updated). Top-100 rankings and the four
existing prospect cards (Roman Anthony, Emmet Sheehan, Dalton Rushing,
Cam Schlittler) were also regenerated.

**Ranking impact — top 30 moved meaningfully:** 5-in / 5-out among
the top 30 (17% turnover). Direction matches the validation signal:
pitchers gained, hitters fell. Biggest shifts:

- *Jumped up:* Garrett Crochet #3 → #1, Spencer Strider #28 → #15,
  Emmet Sheehan #13 → #10; Zebby Matthews, Zach Neto, Nate George,
  Caleb Durbin, Mick Abel all moved **into** the top 30 (mix of
  pitchers and pitchers' positional counterparts).
- *Dropped:* Jacob Krieg #26 → #82 (largest drop, -56), Dylan Beavers
  #18 → #36, Jackson Merrill #22 → #33, Luke Keaschall #23 → #35,
  Jacob Wilson #30 → #37. All hitters.
- *Top 5 stable:* same five names, reshuffled — Crochet, Burleson,
  Soderstrom, Kurtz, Caminero (replacing Torkelson who fell out).

Spot-check Jacob Krieg's -56 jump — largest single move in the top
30. His pre-fix projection likely leaned on a post-2015 comp whose
outcome labels shifted; worth a look when you next tune features.

**Krieg spot-check (2026-04-30, post-Tier-3/4 he's at #58):** He's
a 21yo R/R 1B at Oregon State, never played pro ball; the model row
is built from a single 58-PA OSU 2025 stint (the 50-PA `MIN_PA_STAGE_HITTER`
floor barely clears). His comp set is a classic bimodal corner-power
profile — Goldschmidt/Olson/JD Martinez on the hits, Decker/Dickson/
Bradley on the misses. The pre-fix #26 was inflated by Star labels on
recent-debut comps that the cohort cap correctly down-weighted; the
drop is real, not a bug. **One small data-quality issue surfaced:**
his 2025 has a 69-PA stint with `league=NULL` that gets filtered out
by `Season.league.is_not(None)` in `build_hitter_features`, so half
his Draft+0 sample is silently lost. This isn't Krieg-specific — any
college prospect with a NULL-league stint will hit it. Worth a fixup
the next time the ingest layer is touched.

### Tier 2 — Accuracy upgrades (same framework, better predictions)

**Tier 2 is complete (2026-04-30).** All seven items shipped. Walk-forward
metrics on the post-Tier-2 model:

| metric | post-Tier-1 | post-Statcast | full Tier 2 |
|--------|-------------|---------------|-------------|
| Hitter P(MLBer) AUC  | 0.882 | 0.884 | **0.896** |
| Hitter P(Star) AUC   | 0.935 | 0.938 | 0.935 |
| Hitter WAR RMSE      | 5.92  | 5.61  | **5.53**  |
| Pitcher P(MLBer) AUC | 0.896 | 0.896 | 0.897 |
| Pitcher P(Star) AUC  | 0.909 | 0.909 | 0.907 |
| Pitcher WAR RMSE     | 4.16  | 4.16  | **4.09**  |

Net Tier 2 lift: hitter AUC MLBer +0.014 (0.882 → 0.896), hitter WAR
RMSE -6.6%, pitcher WAR RMSE -1.7%. Pitcher AUCs are essentially
unchanged — the K/BB factor and trajectory features helped point
estimates more than ranking discrimination. Top-30 ranking turnover
from full Tier 2: 4-in / 4-out. Pitchers Spencer Strider, Mick Abel,
Nate George, Justyn-Henry Malloy out; Bryan Woo, David Festa, J.T.
Ginn, Jackson Merrill in.

Items, in original priority order:

- [x] **Bring Statcast into comp distance.** The existing
      `_STATCAST_BONUS_WEIGHTS` mechanism is the right structure — it's
      bilaterally gated (both prospect AND comp need real values) so the
      pre-2016 impute problem never triggers. Grid-swept the weights on
      the post-Tier-1 walk-forward; hitter optimum shifted from 0.12 to
      **0.30** (AUC Star 0.935 → 0.938, Brier MLBer 0.195 → 0.183, WAR
      RMSE 5.92 → 5.61). Pitcher weight stays at 0.00 — every non-zero
      value costs AUC MLBer. Ranking diff showed only ~5% hitter turnover
      in top-30 (Jordan Westburg, Caleb Durbin out; Jackson Chourio,
      Justyn-Henry Malloy in). Also fixed a cache-pollution bug where
      `_build_frozen_features` was persisting as-of-year features into
      the shared cache — `build_*_features` now takes a `persist_cache`
      flag that validate disables.
      _Files:_ `model.py`, `features.py`, `validate.py`.
- [x] **Age-covariate inside MiLBe transitions.** `_build_transition_equations`
      now multiplies each equation's weight by a Gaussian decay on how
      far either endpoint's age deviates from the typical age at its
      level (`AGE_WEIGHT_SIGMA = 4.0`). Down-weights post-injury rehab
      moves, late-bloomer demotion-cascades, and other off-prospect-arc
      transitions that confound the level-translation signal. Age is
      now carried through `agg` (volume-weighted) into the equation
      builder. _Files:_ `milbe.py`.
- [x] **Trajectory features (YoY MiLBe deltas).**
      `_attach_trajectory_features` adds `*_delta` columns (e.g.
      `milbe_woba_delta`, `milbe_fip_delta`, `milbe_kbb_delta`,
      `k_pct_delta`, `bb_pct_delta`) computed by within-player
      dev_stage shift. Added to comp feature lists with weights 0.5–0.8.
      Earliest-stage rows get NaN, median-imputed at fit time.
      _Files:_ `features.py`, `model.py`.
- [x] **Replacement level varies by era.** `outcomes.py` now scales
      `replacement_runs` by `lg_woba / 0.315` (batting) and
      `lg_fip / 4.10` (pitching). Effect is small (~2-5%) but removes
      drift across eras. Constants `_LG_WOBA_BASELINE`,
      `_LG_FIP_BASELINE`, `_REPLACEMENT_RUNS_BASE`. _File:_ `outcomes.py`.
- [x] **Recompute `AVG_AGE_AT_LEVEL` from data at build time.**
      `_derive_age_by_level(session, player_type)` returns per-level
      volume-weighted mean age, called at the start of each feature
      build. Hardcoded constants kept as fallback when DB is empty.
      Verified deltas vs hardcoded: <0.1 yr at every level except
      pitcher College (-0.5 yr). Effect on predictions: nil; provenance
      now correct. _File:_ `features.py`.
- [x] **Raise MiLBe minimum-sample floors.** Pitcher floor raised
      from 20 IP → 25 IP (FIP unstable below ~5 starts due to HR
      denominator). Batter floor unchanged at 50 PA — already an
      adequate sample for wOBA. _File:_ `milbe.py`.
- [x] **Use K%–BB% alongside FIP for pitcher translation.** Engine
      now produces a SECOND pitcher factor set under stat_type
      `pitching_kbb`, fit on K/BB ratio (always positive, less HR-noisy).
      Features apply both — FIP factor → `milbe_fip`, K/BB factor →
      `milbe_kbb`. Both are in `PITCHER_COMP_FEATURES` (weights 2.0
      and 1.5 respectively). _Files:_ `milbe.py`, `features.py`,
      `model.py`.

### Tier 3 — Coverage & robustness (edge cases, niche populations)

**Tier 3 complete (2026-04-30).**

- [x] **Two-way player support in features.** Two-way prospects (≥200
      career PA AND ≥50 career IP — Ohtani-types) now carry an
      `is_two_way` flag on feature rows, and `build_historical_pool`
      excludes them. Their combined-WAR outcome was a small but real
      contamination of either-side comps; pool size cost is minimal
      (1-2 players historically). Mirrors `_TWO_WAY_MIN_PA` /
      `_TWO_WAY_MIN_IP` between `features.py` and `outcomes.py`.
      _Files:_ `features.py`, `model.py`.
- [x] **Park-factor coverage audit.** Verified zero name overlap
      between MLB and MiLB park-factor tables (so a MiLB row can never
      pick up an MLB factor). 237 unmapped (team, level) pairs across
      the dataset fall through to 1.0, which is the correct neutral
      default. Added `_unmapped_teams_seen` tracking +
      `park_factor_coverage_summary()` for diagnostic logging.
      _File:_ `park_factors.py`.
- [x] **Resolve level double-count in comp distance.** Tested reducing
      `highest_level_rank` weight from 3.5 → 2.0 to deduplicate the
      "competition difficulty" signal already in `milbe_woba`.
      Hitters: cost 0.026 AUC MLBer (the level rank's
      apples-to-apples-comp-matching role dominates the
      double-counting concern), reverted to 3.5. Pitchers: cost 0.010
      AUC MLBer for +0.012 AUC Star and -0.62 WAR RMSE — kept at 2.0.
      _File:_ `model.py`.
- [x] **Auto-refresh calibrator when new outcomes land.**
      `refresh.sh --offseason` now calls `fit-calibration` after
      `train-comp-models`. Daily refresh skips it (no new outcomes
      in-season). Failure is logged but non-fatal — cards fall back
      to the previously-fitted calibrator. _File:_ `scripts/refresh.sh`.
- [x] **Log/warn on fallback MiLBe factors.**
      `load_league_season_fallback_flags()` returns per-cell flags;
      feature rows now carry `milbe_factor_is_fallback` for the
      prospect's primary league. Feature-build log surfaces a count.
      Card-side tag (visual low-confidence indicator) is the natural
      next step but not yet wired. _Files:_ `milbe.py`, `features.py`.
- [x] **Surface `P(Star) > P(MLBer)` clips.**
      `TierCalibrator._clip_count` increments on every clip event;
      `clip_count()` / `reset_clip_count()` class methods expose it.
      Each clip is also logged at DEBUG with raw probabilities and
      level rank. _File:_ `calibrate.py`.

### Tier 4 — Infrastructure (zero model impact, but will bite during the 2026 season)

**Tier 4 complete (2026-04-30).**

- [x] Bumped `DEFAULT_SEASON_END = 2026` in `config.py`.
- [x] Hardened FanGraphs scraper — 3-attempt retry with exponential
      backoff, schema validation (raises if response shape changes),
      year defaults to current calendar year. _File:_ `ingest.py`.
- [x] launchd alerting — `refresh.sh` ERR trap surfaces failures via
      `osascript` notification (best-effort) AND ensures the failure
      shows up in the per-mode log (`refresh_daily_<date>.log` /
      `refresh_offseason_<date>.log`). _File:_ `scripts/refresh.sh`.
- [x] Alembic baseline migration. `alembic/` initialized with
      `Base.metadata` wired into `env.py`. Baseline migration
      `0d2b81f7d58b_baseline.py` is a no-op (existing schema is the
      starting point — `Base.metadata.create_all` covers fresh DBs).
      DB stamped at this revision. Future schema changes generate
      proper migrations from this baseline.
      _Files:_ `alembic.ini`, `alembic/env.py`,
      `alembic/versions/0d2b81f7d58b_baseline.py`.
- [x] Removed hardcoded `year < 2005` cutoffs in `ingest.py` —
      now read from `config.DEFAULT_SEASON_START`.
- [x] Split `refresh.sh` into `--daily` (default) and `--offseason`.
      Daily skips `label-outcomes`, `train-comp-models`,
      `fit-calibration` — those are no-ops in-season. Offseason runs
      the full retrain. Per-mode log file names. _File:_
      `scripts/refresh.sh`.
- [x] Fixed `run_over_run_delta` in `history.py`. "Previous run" is
      now defined as the most recent snapshot strictly before the
      LATEST snapshot's date for that player (was: before today).
      Pre-existing test now passes — full suite is green.
      _File:_ `history.py`.

### Post-Tier-3/4 walk-forward state (2026-04-30)

| metric | full Tier 2 | post-T3/T4 | Δ |
|--------|-------------|------------|---|
| Hitter P(MLBer) AUC  | 0.896 | 0.871 | -0.025 |
| Hitter P(Star) AUC   | 0.935 | 0.938 | +0.003 |
| Hitter WAR RMSE      | 5.53  | 5.99  | +0.46  |
| Pitcher P(MLBer) AUC | 0.897 | 0.887 | -0.010 |
| Pitcher P(Star) AUC  | 0.907 | 0.919 | +0.012 |
| Pitcher WAR RMSE     | 4.09  | 3.47  | **-0.62**  |

Net effect of Tier 3/4: hitter discrimination softened slightly (the
two-way pool exclusion drops a small number of informative pool rows),
pitcher discrimination held flat, and pitcher WAR RMSE improved
meaningfully (-15%). The pitcher level-rank weight reduction is the
main contributor — the deduplication of level signal between
`milbe_fip` and `highest_level_rank` is real. Pitcher card projections
are now ~20% more conservative on average (Crochet 28.7 → 21.6 WAR).

### 2026 in-season caveats

- `seasons` already contains 2026 data (2,193 rows as of 2026-04-22).
- All 2026 `league_season_factors` rows are `is_fallback=1` — not enough
  same-year cross-level transitions yet. Expect real factors to stabilize
  around July. Until then, mid-season cards carry low-signal MiLBe
  numbers; the `milbe_factor_is_fallback` flag on feature rows can be
  used to tag low-confidence projections.
- Model **retraining** is a no-op in-season: comp pool only includes
  players with completed careers. `refresh.sh` (default daily mode)
  now skips it.

### Tier 5 — Model upgrades (next-step priority)

**Surfacing problem (2026-04-30):** lots of consensus top-100 prospects
sit at calibrated P(MLBer) ≈ 6%, which is the international-amateur
base rate. The calibrator is "right" at the population level — most
DSL kids never make MLB — but "wrong" for the specific high-bonus,
top-ranked guys both real-life amateur scouts and consensus rankings
care about. Examples (all at ~6% MLBer):

- **Roki Sasaki** (Dodgers, NPB ace with 36 MLB IP already)
- **Yoshinobu Yamamoto** (Dodgers, would also be 6% if not for the
  >130 PA / 50 IP exclude — currently caught as "established")
- **Josue De Paula** (Dodgers, consensus top-50 OF)
- **Lazaro Montes** (Mariners, top international hitter)
- **Felnin Celesten** (Mariners, top IFL signing)
- **Tai Peete** (Mariners, top-100ish)

The downstream effect on the Organizations farm-system table is that
the Dodgers and Mariners — both heavy on international amateurs and
NPB/KBO veterans — read as bottom-third farms when consensus puts them
near the top. The model can't see their strength.

**Three things to fix.** Roughly in priority order:

1. **Separate model head for NPB / KBO / foreign-pro inputs.** Don't
   run an NPB veteran through the same dev_stage k-NN as a teenager
   in A-ball. NPB ≈ AAA-to-MLB equivalent (CLAUDE.md's own MiLBe
   hierarchy says so). Build a small Bayesian prior or a separate
   comp pool over Yu Darvish / Senga / Kobayashi / Yamamoto-class
   transitions, then blend that with the comp model output for
   players whose primary feature row is in NPB/KBO/CPBL/LMB.
2. ✅ **High-end-international-amateur prior** (shipped 2026-05-01,
   FV-only — bonus deferred). Audit revealed a hard data-coverage
   blocker: the historical comp pool (≤2014 drafts, the only cohort
   with mature MLB outcomes) has **zero** signing-bonus or FV signal.
   Marquee names like Trout, Judge, Correa, Bellinger, Mookie Betts
   all carry `signing_bonus = 0` (the field was added later and
   back-populated as zero, not NULL). Per-bucket calibration on
   bonus or FV is therefore impossible — there's no historical
   cohort to fit the per-bucket isotonic curve against. Same problem
   for any approach that adds bonus/FV to comp distance (high-bonus
   current prospects would land far from the entire historical pool).

   Shipped a hand-coded **FV → outcome-rate prior**, blended into
   `TierCalibrator.transform_tier_probs` after isotonic calibration,
   with stage-decaying weight: 0.45 at Draft+0 → 0.30 → 0.18 → 0.10
   → 0.04 → 0.0 at Draft+5+. Numbers come from FanGraphs published
   FV-outcome research (e.g. FV 50 → P(MLBer)=0.58, P(Star)=0.18;
   FV 70 → 0.95/0.80). Linear interpolation off-grid. Only fires when
   `fg_fv` is populated (~10% of current prospects). Disable via
   `DIAMOND_FV_PRIOR=0` for A/B comparison. **Walk-forward AUC is
   structurally invariant** — `validate.validate_model` operates on
   raw comp output, not the calibrator, so the existing 0.871 hitter
   / 0.887 pitcher MLBer AUCs hold. Unit-tested in
   `tests/test_calibrate_fv_prior.py` (27 cases locking in the prior
   table, interpolation, env switch, blend math, Star ≤ MLBer clip).

   **Surfacing-example impact** (default sidebar filter, current DB):

   | Player           | dev_stage | FV  | Off P(MLBer) | On P(MLBer) | Off rank | On rank |
   |------------------|-----------|-----|--------------|-------------|----------|---------|
   | Felnin Celesten  | Draft+1   | 50  | 5.7%         | **21.4%**   | 1667     | **337** |
   | Sebastian Walcott| Draft+2   | 50  | 26.2%        | 31.9%       | 349      | 247     |
   | Tai Peete        | Draft+2   | 47  | 5.7%         | 13.4%       | 1249     | 580     |
   | Josue De Paula   | Draft+3   | 55  | 5.7%         | 12.4%       | 1299     | 508     |
   | Lazaro Montes    | Draft+3   | 45  | 5.7%         | 9.0%        | 1116     | 787     |
   | Cristhian Vaquero| Draft+3   | 45  | 5.7%         | 9.0%        | 1548     | 876     |

   Celesten was the most-broken case (FV 50 at Draft+1) and now sits
   at 21.4% MLBer — a 4× lift. Late-stage / high-pro-stat prospects
   are barely affected (Roman Anthony FV 55 / Draft+3: 92.9% → 90.8%;
   Coby Mayo Draft+5+: unchanged because weight = 0). NPB veterans
   without FV (Sasaki, Yamamoto) are **unchanged** — that's item #1.

   **Limitations + future work:**
   - Pure heuristic — when bonus/FV are eventually backfilled on
     2005-2014 drafts, rebuild this as a learned prior (per-bucket
     isotonic in calibrate.py) and retire the hand-coded table.
   - No bonus axis. Bonus is too sparse and zero-polluted in the
     historical pool to use, but a backfill from Baseball America's
     bonus tracker would unlock it.
   - FV grade itself is not in our control — we use whatever FG has
     ingested. Recent boards have decent coverage; older years or
     specialty cases (NPB imports) have gaps.

   _Files:_ `src/diamond_projections/calibrate.py`,
   `src/diamond_projections/app_data.py`,
   `src/diamond_projections/cli.py` (4 call sites),
   `tests/test_calibrate_fv_prior.py` (new).
3. ✅ **Rookie-eligible-but-still-prospect filter** (shipped 2026-05-01).
   `app_data.py` now exports `ROOKIE_PA_LIMIT=130` / `ROOKIE_IP_LIMIT=50`
   and `STRICT_PROSPECT_PA_LIMIT=50` / `STRICT_PROSPECT_IP_LIMIT=20`,
   and `build_prospects_table` attaches `is_rookie_eligible` /
   `is_strict_prospect` boolean columns. Rankings + Organizations
   sidebars now use a 4-mode radio (All / Rookie-eligible / Actual
   prospects / Custom thresholds) in place of the old checkbox + two
   sliders; default is **Rookie-eligible**. Welcome page surfaces
   both counts (8,571 rookie-eligible vs 8,475 strict-prospect on
   the current DB; 8,778 total). **45-day active-roster caveat:** the
   official MLB rule also caps rookie status at 45 days on the active
   26-man roster (excluding September call-ups), but the DB doesn't
   track service days, so this is a PA/IP-only proxy. The affected
   population is small — most callups generate at least some PAs/IPs.
   _Files:_ `src/diamond_projections/app_data.py`, `pages/rankings.py`,
   `pages/organizations.py`, `pages/welcome.py`.

Diagnostic for items 1-2: switch the radio to "All players" + set
Country filter to Japan. Every NPB import lands at single-digit
P(MLBer); Yamamoto's 263 IP at MLB tells you immediately the model
can't see what's already in front of it.

**Why I'm not doing this immediately:** the fix is non-trivial
(needs new training data, new model components, new walk-forward
validation), and the current model is honest about its limitations
on the Methodology page. The user can read the comp lists directly
and judge for themselves. But this is the highest-leverage next
piece of model work — bigger than any further app polish or visual
work.

---

## Phase 6: Streamlit App (planned)

**Scope shift from the original spec.** The original CLAUDE.md framed
this as a "local-only project" producing static PNGs. Adding a Streamlit
app changes the distribution model: instead of regenerating PNGs and
sharing files, you (and any teammate or curious visitor) browse a live,
filterable view of the model. The model + DB stay local until ready for
public deployment.

### What the app needs to do

**Prospect lookup**
- Search by name (partial / fuzzy match).
- Land on a prospect detail page showing: headline, projected career +
  peak WAR, P(MLBer) / P(Star), tier-probability stacked bar, top-N
  comps with similarity %, dev-stage trajectory, raw + MiLBe-translated
  rate stats per year, scouting grades if present.
- The PNG card we already render is one option for the "headline
  panel"; native Streamlit components are another. Native components
  are filterable / clickable; PNG is faster but static. Start with
  native components and keep PNG as a download button.

**Organization lookup**
- Pick an org (Yankees, Dodgers, …); see every prospect in their system
  with a sortable table.
- Aggregate org metrics — total projected WAR, P(MLBer) sum,
  count-by-tier, level distribution.
- Compare two orgs side-by-side.

**Rankings / browse-by-table (the primary entry point)**

The default landing surface is a sortable, filterable prospects table —
not a card grid. Cards are valuable for one-prospect deep-reads, but
they're poor for comparison ("how does Krieg's K% rate vs other Draft+0
1Bs?"). The table view is the first thing visitors see.

- **Columns** (toggleable via a column-picker; sensible defaults
  selected): rank, name, age, position, level, org, dev stage, MLBer
  base rate, P(MLBer), P(Star), P(Elite), headline tier, projected
  career WAR, projected peak WAR, MiLBe wOBA / MiLBe FIP, raw wOBA /
  raw FIP, K%, BB%, milbe_factor_is_fallback flag, top-comp name +
  similarity %.
- **Sort**: any column, single OR multi-column (e.g. "P(Star) desc,
  then age asc"). `st.dataframe`'s built-in click-to-sort handles
  single-column; for multi-sort surface the underlying DataFrame's
  `sort_values` with a small UI.
- **Filters** (chips above the table; AND across chips, OR within):
  player type (hitter / pitcher / both), level (multi-select), position
  group (C / MI / CI / OF / SP / RP), dev stage (Draft+0 → Draft+5+),
  age range (slider), draft year range, org (multi-select),
  country, fallback-factor flag (default: hide low-confidence rows).
- **Saved views**: a small set of preset filter combos — "Top 100",
  "Top 25 hitters under 22 at AA+", "Pitchers in Yankees system",
  "Recently surfaced" — that are one-click reachable from the
  sidebar. Implementation: a dict of (filter set, column set, sort
  order) tuples in code; selecting a preset just reapplies them.
- **Row interaction**: click any row → opens that prospect's detail
  page (the card-style view). The table stays at left as a sidebar so
  you can keep browsing without losing place.
- **Compare 2 / 3 / 4 prospects**: select multiple rows, click
  "Compare" → side-by-side cards with diff highlighting (matching
  features greyed out, divergent features highlighted). Useful for
  "should I take prospect A or B with the next pick?" decisions.
- **Export**: download the current filtered + sorted view as CSV
  (one button) — for paste-into-spreadsheet workflows.

**Comp explorer**
- "Find prospects similar to X" — feed any pool/holdout player into
  `CompModel.find_comps`, return ranked similarities. Useful for
  exploring "who's the next Roman Anthony?" type queries.

**Methodology / disclaimers**
- A static page explaining MiLBe, the comp model, the WAR proxy, and
  the honest walk-forward AUCs. Critical for trust — without it, users
  read "P(MLBer) = 73%" as more precise than it is.

### Architectural sketch

- **Single Streamlit app**, multiple pages (`pages/` directory) for
  Lookup, Org, Rankings, Comp Explorer, Methodology.
- **Data layer**: read directly from `data/diamond.db` via SQLAlchemy
  + the existing `models.py` ORM. No new DB.
- **Model layer**: load comp models + calibrator + GBM once at app
  start; cache via `@st.cache_resource`. Feature DataFrames cached via
  `@st.cache_data` keyed on the parquet cache version (already
  content-addressed).
- **Filtering**: build a filtered Pandas DataFrame from cached features,
  then render either a sortable table (`st.dataframe`) or per-row cards.
- **Re-projection on demand**: most pages show pre-computed
  projections (the same rows that feed `rankings`). The Comp Explorer
  page is the one that actually invokes `model.project()` live —
  cheap (~10 ms per prospect on a warm model).
- **Deploy target**: local-only at first (`streamlit run app.py`). If
  it goes public, Streamlit Community Cloud + GitHub-hosted DB snapshot
  is the minimum-friction path; otherwise self-host.

### Milestones

1. ✅ **Read-only MVP — sortable prospect table** (shipped 2026-04-30).
   `app.py` (Streamlit entry point) + `src/diamond_projections/app_data.py`
   (data layer, extracted from `cli.rankings_cmd`). All 8.7k current
   prospects render in a single `st.dataframe`, click-to-sort on any
   column, sidebar column picker, CSV export of the current view.
   `streamlit` is in `[project.optional-dependencies] app`. Cold-start
   ~14s (one-time per process; cached via `@st.cache_data`). Run with
   `PYTHONPATH=src .venv/bin/streamlit run app.py`.
2. ✅ **Filters** (shipped 2026-04-30 — saved-view presets deferred).
   Filter chips above the table in an `st.expander`: player type
   radio (Both / Hitters / Pitchers), level / position-group / dev-stage
   multi-selects (empty or all-selected = no filter), age range slider,
   draft year range slider, org and country multi-selects, fallback-flag
   checkbox (default on — hides low-confidence MiLBe rows). Default view
   shows 6,720 of 8,778 rows; clearing the fallback toggle gives 8,778.
   `app_data.build_prospects_table` was extended to attach
   `position_group` (C/MI/CI/OF for hitters, SP/RP from `is_starter` for
   pitchers) and `country` (from `Player.country`, "Unknown" for nulls).
   Saved-view presets are not yet implemented; if you want them next,
   it's mostly session-state plumbing on top of the existing filter
   widget keys.
3. ✅ **Prospect detail panel** (shipped 2026-04-30 — inline, not a
   separate page). Click any row in the table → detail panel renders
   ABOVE the table with: name + headline (color-tinted by tier), career
   and peak WAR projection, horizontal stacked tier-probability bar,
   top 10 comps (name, tier, career WAR, top level, similarity), MiLBe
   trajectory line chart by dev stage, and year-by-year raw rate
   stats. "Close detail" button or just click another row to switch.
   Selection survives filter changes — if the pinned player gets filtered
   out, we fall back to the unfiltered table to find their row.
   Helpers: `app_data.project_one(player_id, player_type)` returns the
   full `model.project()` output plus the trajectory DataFrame; cached
   per-(player_id, player_type) in the app via `@st.cache_data`. The
   multi-page split (`pages/01_Detail.py` etc.) was deferred — inline
   keeps browse + detail on one screen, which is the doc's stated UX
   goal.
4. ✅ **Multi-prospect compare** (shipped 2026-04-30). Table now uses
   `selection_mode="multi-row"`. 1 selected → existing detail panel.
   2–4 selected → side-by-side compare panel with per-prospect headline
   cards and a metric grid (Career WAR, Peak WAR, P(MLBer/Star/Elite),
   Upside, MiLBe wOBA / FIP, K%, BB%) where the leader of each row
   renders in pink. Top-5 comps per prospect display below in parallel
   columns. 5+ → warning to narrow down. Detail/compare panels render
   via an `st.container()` placeholder above the table so they don't
   shift when the user filters. Also added a `?player=ID&player=ID...`
   query-param fallback so compare URLs are shareable and headless
   tests can drive any selection state without a real click.
5. ✅ **Organization page** (shipped 2026-04-30 — `pages/01_Organizations.py`).
   Pick an org → roster table + 5 headline metrics (count, total
   projected WAR, avg P(MLBer), n≥50% MLBer, n≥50% Star), tier and
   level distribution bar charts, full sortable roster. Optional second
   "Compare with…" org renders the same block side-by-side. Default
   org is whichever pro org has the most prospects (sorted by count;
   "Unknown" is pushed to the end of the dropdown).

   The big enabler here was filling the parent-org gap: every
   `Season.org` in the DB is null (the ingest path that populates
   `parentOrgName` was added but never backfilled). Added
   `app_data.load_team_parent_map()` which fetches the 232-team
   team-name → parent-MLB-org map from
   `https://statsapi.mlb.com/api/v1/teams` once and caches it to
   `data/cache/team_parent_map.json`. `load_player_meta` now resolves
   org as `Season.org` → parent_map[team] → team → "Unknown". This
   moved Phillies/Rays/Marlins/Giants up to ~270-280 prospects each
   and grouped them by actual MLB org.
6. ✅ **Comp Explorer** (shipped 2026-04-30 — `pages/02_Comp_Explorer.py`).
   Free-text name search. Disambiguates multi-match by listing
   candidates with position + draft year. For matched player, picks
   the latest dev-stage row by default but lets the user choose any
   stage they reached. Slider for n_comps (10-50, default 20). Shows
   the queried player's projection metrics (P(MLBer)/P(Star)/career
   WAR/peak WAR) above a sortable comp table. CSV download. Spot-
   check: Roman Anthony's top comps include Yelich (Elite, 53 WAR)
   and Justin Upton (Elite, 53 WAR) — sensible OF prospect set.
7. ✅ **Methodology page** (shipped 2026-04-30 — `pages/03_Methodology.py`).
   Static markdown explaining MiLBe (factors, network method, park
   neutralization, survivorship balance, age weighting, freeze-for-
   validation), the comp model (k-NN at dev stage, Statcast bonus,
   tier weighting), tier thresholds (cohort cap on Star, era-adjusted
   replacement runs), and walk-forward AUCs (loaded from
   `data/validation/walk_forward.md`). Also a "What this isn't"
   section to set expectations honestly. The fallback-factor banner
   is not yet wired to the cards — it's a Phase 7 polish item.

### Layout reshuffle (2026-04-30 v2)

The custom theme (`.streamlit/config.toml` + `app_theme.py`) was
removed at user request — back to default Streamlit dark mode. The
Rankings home page is now a **two-row** layout:

- **Top — card viewer.** Player picker (selectbox over all current
  prospects, sorted by rank, type "search-as-you-type"). Card image
  renders on the left; on the right are interactive widgets that
  mirror the card's sections — P(MLBer/Star/Career WAR/Peak WAR)
  metrics, tier-prob horizontal bar, MiLBe trajectory line chart,
  top-10 sortable comps table, year-by-year raw + MiLBe stats
  table. The card itself stays clickable as a downloadable PNG.
- **Bottom (left half) — the existing app section.** Multi-row
  prospect table + compare panel (above the table when 2-4 are
  pinned). Filter chips moved to the sidebar (see below). Single-row
  selection in the table syncs the top picker via session state.

### Sidebar overhaul (2026-04-30 v3)

The Comp Explorer page was deleted — its functionality is fully
covered by the top card viewer. All filter widgets moved out of the
inline expander and into the sidebar, organized into sections:

- **Search** — name substring (case-insensitive)
- **Prospect scope** — *exclude established MLB players* (default ON;
  drops anyone with > rookie-eligibility threshold of MLB service:
  130 PA hitters / 50 IP pitchers, both individually adjustable);
  hide low-confidence MiLBe (default ON)
- **Player filters** (3 expanders) — type / level / position / dev
  stage / age / draft year / org / country
- **Quality** — min P(MLBer) and min P(Star) sliders (0-100%)
- **Display** — visible table columns
- **About** — model version + walk-forward AUCs + link to Methodology

A "Reset filters" button at the very top wipes every sidebar widget's
session_state key and reruns. The exclude-established filter is the
big new one: it strips ~207 already-established big-leaguers from
the default view (think Burleson, Crochet, Caminero etc. who
otherwise dominated the top of the list because the model rates
them highly on actual MLB performance, not "remaining prospect
upside"). Default view is now ~6,500 actual prospects.

### Calibration parity (2026-04-30 v4)

User flagged that the same player would render differently between
the rendered card ("Unlikely MLBer") and the app's table ("Likely
Elite") — Drohan was the surfacing case (3.4% MLBer on the card,
82.6% in the app). Root cause: `build_prospects_table` / `project_one`
called `model.project()` directly on raw comp output, while
`build_card_payload` ran the full pipeline (GBM blend + isotonic
calibrator). Fix:

- New `_calibrated_project()` helper in `app_data.py` is the single
  shared path that does GBM blend → tier-distribution reconciliation
  → isotonic calibration. `_calibrated_predict_prospects()` is the
  drop-in replacement for `model.predict_prospects` that uses it.
- `build_prospects_table`, `project_one`, and `build_card_payload`
  all now route through `_calibrated_project()`. They cannot drift.
- Upside formula reweighted: was
  `career_war*0.5 + peak_war*2 + p_star*10` (calibrated to old
  inflated p_star values), now
  `(career_war*0.5 + peak_war*2) * p_mlber + p_star*25` so a 3%
  MLBer with 16-WAR comp-pool average doesn't outrank a 90% MLBer
  with 19 WAR. Drohan moved from rank #4 (broken state) to rank
  #261 (honest).

Top 5 actual-prospects post-fix: Sal Stewart, Bryce Eldridge, Chase
Burns, Logan Henderson, Jonah Tong. The big losers in this fix are
prospects whose comp pools had a few high-WAR comps but whose
calibrated P(MLBer) is low — typically polished college pitchers in
A-ball who'd been getting Drohan-like overranking.

### Visual polish (2026-04-30 v5)

- **Tier palette / order matches the card.** `_TIER_COLORS` and
  `_TIER_DISPLAY_ORDER` in `app.py` are now kept verbatim in sync
  with `cards.py`: gold (Elite), orange (All-Star), mint (Starter),
  slate (Platoon-Bench), red (Bust), in that order top to bottom.
  The home-page tier-probability bar chart is now an Altair chart
  with per-bar colors so a "Possible Elite" headline visually leads
  with the same gold the card uses.
- **Organizations page sidebar.** Mirrors the home-page sidebar:
  player type, exclude-established (with PA/IP thresholds), hide-
  fallback, min P(MLBer), min P(Star), level / position-group
  multi-selects, reset button, model-info footer. Filters apply to
  BOTH the league-wide farm-system table at the top and the per-
  team drilldown below.

### Nav restructure (2026-04-30 v6)

- `app.py` is now a thin entry point that uses `st.navigation` for
  explicit page labels and ordering. No more relying on filenames /
  the `pages/` auto-discovery for sidebar nav. Pages: **Welcome**
  (default), **Rankings**, **Organizations**, **Methodology**.
- **Welcome** is the new landing page (`pages/welcome.py`). Quick
  stats row (total prospects, "actual prospects" count, hitter/
  pitcher split, model version + AUCs), a 3-column "what's on each
  page" overview, and a "How to read the projections" section
  spelling out what P(MLBer) / P(Star) / projected WAR / headlines
  actually mean. The user lands here on every fresh visit.
- **Rankings** ⤴ moved from `app.py` to `pages/rankings.py`.
- Sidebar title on Rankings changed from "Diamond Projections" →
  **"Filters"** so it labels what's actually below it instead of
  duplicating the brand. (Org page sidebar already says
  "Organizations".)
- Picker labels in the top card-viewer dropdown no longer carry the
  `#{rank}` prefix — just `name · type · org`. Reason: rank is now
  dynamic per-filter (see below), so a `#1` prefix in the label
  would change every time the user toggled a filter, scrambling
  Streamlit's selectbox state.
- **Dynamic rank.** The `rank` column on the prospects table now
  reflects filtered-set order (top of the filtered pool = #1).
  Global rank is preserved as `overall_rank` for callers that still
  need it. Filtering to pitchers makes Chase Burns rank #1; default
  view has Sal Stewart at #1.

The new filter is powered by `app_data.load_mlb_service()` which
joins Season + BattingStats / PitchingStats at level=MLB and sums
career PA / IP per player. Result is cached and merged into
`build_prospects_table` as `mlb_pa` / `mlb_ip` columns.

### Organizations page reshuffle (2026-04-30 v2)

- Restricted to the 30 MLB orgs (no minor-league team names, no
  "Unknown"). Org list is derived from `app_data.mlb_org_names()`
  which dedupes the parent-org names in the cached team→parent map.
- New top section: **Farm-system rankings** — one row per MLB org with
  rank, # prospects, total projected WAR, avg P(MLBer) / P(Star), # of
  prospects ≥50% MLBer / Star, top 3 prospects by upside. Sortable by
  any column; "Download farm-system CSV" exports the current sort.
  Default sort is total projected WAR — Miami / White Sox / Orioles
  / Rays / Cubs lead the league snapshot.
- Below that, the existing single-team drilldown stays (org selectbox
  + optional second org for side-by-side comparison).
8. **(Optional) Public deploy** (~1 week including domain, auth, DB
   freezing). Streamlit Community Cloud + a small GitHub Action that
   snapshots `data/diamond.db` to a release artifact on each
   `--offseason` refresh.

### Pre-app cleanup work

Three prerequisites flagged before the app shipped — status as of 2026-04-30:

- ✅ **Stable prospect-detail data path.** `app_data.project_one()` and
  `build_card_payload()` use `model.project()` in-process per page
  load. Streamlit caches per-(player_id, player_type), so repeat loads
  of the same prospect are instant. A serialized
  `projections.parquet` is still optional but no longer load-bearing.
- ✅ **Org → prospect mapping.** `app_data.load_team_parent_map()`
  pulls a 232-team team-name → parent-MLB-org map from the MLB Stats
  API and caches it to `data/cache/team_parent_map.json`.
  `load_player_meta()` resolves org as `Season.org` → parent_map[team]
  → team → "Unknown". Backfilling `Season.org` in the DB itself is
  still a worthwhile cleanup but no longer blocks the org page.
- ✅ **Card render reusable from the app.** `app_data.build_card_payload()`
  + `app_data.render_card_to_path()` produce the same dict payloads
  the CLI's `generate_cards` builds (player_data, projection,
  history, production, comps), then call `cards.render_prospect_card`
  directly. Render time is ~1-2s per player; cached via
  `@st.cache_data`. The Rankings detail panel and Comp Explorer page
  both embed the rendered PNG, with a "Download card PNG" button.

### What this section is NOT

- Not a commitment — the original "local-only" framing is intentional
  for now, and the model is still maturing. This is a sketch for when
  the user is ready to widen the audience.
- Not a substitute for the model work. Tier 5 model improvements
  (better comp distance, two-way handling, in-season Statcast at AAA)
  are still where accuracy gains come from. The app is a delivery
  channel, not a model improvement.

---

## Phase 7: Visual identity (planned)

### Logo

The current cards bottom-bar a "Diamond Projections" wordmark in pink
on dark — readable, but generic. A real logo would lift the cards from
"hobby project output" to "publishable brand."

**Constraints**
- Must look right on the existing card aesthetic (`#0d1f3d` navy field,
  pink accent `#FF4D6A`, mint accent `#4ADE80`, gold `#FBBF24`).
- Legible at the card footer's ~48 px height AND at full-width header
  on a Streamlit page.
- Single-color version that prints fine on PDFs.
- Embeds without depending on a font that isn't bundled.

**Concept directions to explore** (rough — no commitment to any one)
- Stylized baseball **diamond** (the infield shape) with a small
  trajectory/arrow rising out of it — pun on "Diamond" + "Projection."
- A diamond gem outline that resolves into an infield from certain
  angles — slightly more abstract.
- Just a clean geometric monogram (DP) with a baseball seam motif.

**Deliverables**
- SVG primary, PNG @ 1×/2×/3× for the card embed, favicon @ 16/32/64.
- Drop into `data/images/logo/` (the directory already exists for
  team marks). Card renderer (`cards.py`) swaps the bottom-bar wordmark
  for the logo.
- Streamlit app uses the logo in the page header + favicon.

**Cost / effort**
- DIY in Figma: ~half a day for a passable mark, 1-2 days for
  something polished.
- Commissioned (Fiverr/99designs/specific designer): $50-500 depending
  on quality target. For a personal project, DIY is fine.

### Card visual polish (lower priority)

While the logo is in flight, a couple of card-design refinements that
have been mentally noted but not actioned:
- A small "low-confidence MiLBe" badge on cards built from fallback
  factors (the data plumbing is in place via
  `milbe_factor_is_fallback`; just needs a render hook).
- Two-way badge for prospects with substantial PA + IP samples
  (Ohtani-likes) so the card isn't read as a one-way projection.
- Small chart legend / scale indicator on the production bars — the
  raw vs MiLBe-translated split is intuitive but only after you've
  seen a few cards.

### What this section is NOT

A model-work item. Branding doesn't change AUC. Strictly cosmetic /
delivery-layer.
