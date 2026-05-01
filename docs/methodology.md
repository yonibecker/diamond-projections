# Diamond Projections — Methodology

Diamond Projections is a comp-based baseball prospect projection model
inspired by Nick Iacoban's *Watch the Stats* framework for hockey. It
translates minor-league production to an MLB scale (MiLBe), finds the
most similar historical prospects at each development stage, and reports
a probability distribution over career tiers
(Elite / All-Star / Starter / Platoon-Bench / Bust), a projected career
and peak WAR conditional on the advertised tier, and several supporting
context signals (cohort drift, run-over-run delta, historical comps,
year-by-year production).

This document is the living spec — it reflects the current code as of
model version **v1.1** (hash varies by player-type; printed in card footer).

---

## 1. MiLBe — League/Season Equivalency

For each (league, season) pair, we compute a multiplicative factor that
maps raw wOBA (hitters) or FIP (pitchers) onto an MLB-equivalent scale.
MLB is anchored at 1.0.

Factors are estimated via the **network method**: we find players with
seasons at adjacent levels (preferring same-year mid-season promotions),
take the weighted median of per-PA/BF performance ratios, and chain
through the level hierarchy:

```
DSL → Rookie → A → A+ → AA → AAA → MLB
```

Per-(league, season) cells require ≥15 transitions and ≥10 unique
players to be trusted; otherwise they fall back to (a) the nearest
prior year for the same league, (b) the level-wide mean.

**Park neutralization** is applied BEFORE the MiLBe translation. Each
team gets a park factor (MLB from Baseball Savant 2022–2024; notable
MiLB parks hand-seeded). The player's raw wOBA / FIP is divided by
the park factor before applying the MiLBe multiplier, so Coors
inflation and Petco deflation are removed from the translated number.

---

## 2. Features

Features are computed per `(player, dev_stage)` pair. Dev stages:
Draft+0 through Draft+5+. Aggregation is PA-weighted (hitters) or
IP-weighted (pitchers) across all stints at each stage.

### Hitter features (used in comp distance)

| feature | role | weight |
|---|---|---|
| `milbe_woba` | core production | 3.0 |
| `k_pct` | plate discipline | 1.5 |
| `bb_pct` | plate discipline | 1.5 |
| `iso` | power | 1.0 |
| `babip` | noise channel | 0.5 |
| `hr_rate` | power | 1.0 |
| `age_vs_level` | young-for-level signal | 2.5 |
| `highest_level_rank` | how close to MLB | 3.5 |
| `is_catcher` / `is_middle_if` / `is_corner` / `is_outfielder` | position | 2.5 / 1.8 / 1.5 / 1.5 |
| `height_inches`, `weight_lbs` | bio | 0.3 each |
| `is_international` | signing path | 0.2 |
| `fg_fv`, `hit_future`, `raw_future`, `game_future`, `spd_future`, `fld_future` | scouting grades | 1.0 / 0.4 / 0.3 / 0.3 / 0.2 / 0.2 |

### Pitcher features

| feature | weight |
|---|---|
| `milbe_fip` | 3.0 |
| `k_pct`, `bb_pct` | 2.0 each |
| `hr_per_9` | 1.0 |
| `age_vs_level` | 2.5 |
| `highest_level_rank` | 3.5 |
| `is_starter` | 4.0 (heavy — starter/reliever outcomes diverge) |
| `height_inches`, `weight_lbs` | 0.3 each |
| `is_international` | 0.2 |
| `fg_fv` | 1.0 |

### Age-vs-level curves

Derived empirically (PA/IP-weighted per level) rather than hardcoded.
Split by player type because pitchers debut slightly older at each level:

```
                 Rookie   A      A+     AA    AAA    MLB
Hitter avg age    19.5   21.9   23.1   24.7   28.1   29.2
Pitcher avg age   20.0   22.3   23.5   24.8   27.9   29.2
```

### Statcast features (NOT in comp distance)

Savant leaderboards (2016–present) are ingested for every qualifying
MLB player × season. The columns land on the feature DataFrame:

**Batter:** `sc_avg_ev`, `sc_max_ev`, `sc_hard_hit_pct`, `sc_barrel_pct`,
`sc_xwoba`, `sc_sprint_speed`.
**Pitcher:** `sc_avg_fb_velo`, `sc_avg_fb_spin`, `sc_xera`,
`sc_xwoba_allowed`.

**Important caveat**: Statcast columns are deliberately NOT included in
the comp-distance calculation. The historical pool (drafts ≤ pool-cutoff)
mostly predates 2016 Statcast, so most pool rows have NaN Statcast.
Median-imputing NaN → applying a non-trivial weight creates an artificial
similarity gap between modern holdout players and imputed historicals,
which collapsed validation AUC from 0.95 → 0.52 on an earlier attempt.
Statcast is available on the feature rows for:

- **Card display** (when we decide to surface it)
- **The GBM ensemble** (tree-based models handle NaN natively)

---

## 3. Historical pool

**Inclusion:** drafts from 2005 through `max_year − min_years_matured`,
default `min_years_matured = 10`. This keeps the pool to careers that
have largely played out.

**Two-signal tier labeling** (split by player type because pitchers
accumulate WAR more slowly):

| Tier | Hitter career ≥ | OR hitter peak ≥ | Pitcher career ≥ | OR pitcher peak ≥ |
|---|---|---|---|---|
| Elite | 25 | 5.5 | 20 | 5.0 |
| All-Star | 12 | 4.0 | 10 | 3.8 |
| Starter | 4 | 2.5 | 3.5 | 2.5 |
| Platoon-Bench | 0.5 (or MLBer flag) | 1.0 | 0.5 (or MLBer flag) | 1.0 |
| Bust | — | — | — | — |

Dropping pitcher thresholds from hitter-level values expanded the
pitcher Elite pool from 161 → 266 players, giving elite-projected
pitchers meaningfully richer comp distributions.

**is_mlber** requires 2+ career fWAR-proxy AND 500+ PA (hitters) /
200+ IP (pitchers). **is_star** uses empirically computed 85th-percentile
WAR rate among MLBers.

**Self-exclusion:** `find_comps` masks out rows with
`player_id == prospect.player_id`, so players in the pool whose dev-stage
rows coincide with the prospect's don't match themselves at distance 0.

---

## 4. Comp distance & similarity

Features are imputed (median) then StandardScaled per dev stage, then
multiplied by the per-feature weight vector. Euclidean distance in the
weighted space. Similarity is an exponential decay:

```
similarity = exp(-distance / pool_median_distance)
```

Top-N comps (default N=30) returned with `similarity` and `distance`.

**Similarity contributions** — `explain_similarity(prospect, comp_id)`
returns the top-K features where the prospect and comp differ most
(in weighted-scaled feature space). Surfaced in the `compare` CLI
under "differs most on:".

---

## 5. Projections

### Tier probabilities
```
w_i = similarity_i ^ 2
P(tier T) = Σ_{i in T} w_i / Σ w_i
```

### Monte Carlo bands
Sample 5000 draws from the comps weighted by `w_i`; P10/P25/P50/P75/P90
of career and peak WAR are recorded.

### Tier-conditional WAR
For each tier floor `T ∈ {Platoon-Bench, Starter, All-Star, Elite}`,
we compute the weighted mean of career and peak WAR across comps whose
tier ≥ T. Example for a player with headline "Probable Elite":

- `floor=Platoon`: mean over all non-Bust comps
- `floor=Starter`: mean over Starter + All-Star + Elite
- `floor=All-Star`: mean over All-Star + Elite
- `floor=Elite`: mean over Elite comps only

The card selects the floor that matches the **advertised headline
tier**, so "Probable Elite" shows the expected WAR *if* the player
becomes Elite — not an unconditional mean that would be dragged down
by low-tier comps.

### Empirical-Bayes shrinkage
When the effective comp count at a tier floor is small (e.g. 2 Elite
comps one of which is an outlier), we shrink toward the next-tier-down
mean:

```
shrunk_mean = (eff_n / (eff_n + prior_n)) * raw_mean
            + (prior_n / (eff_n + prior_n)) * next_lower_mean
```

Default `prior_n = 3`, so an Elite floor with 2 effective comps is
60% shrunk toward the All-Star+ mean. Without this, a lone Aaron
Judge comp could inflate a Draft+1 prospect's Elite-floor projection
to 55 WAR.

### Age adjustment
The projected career WAR is scaled by `(1 − fraction_consumed(age))`
so a 25-year-old MLBer doesn't get credited for 11 years they've
already played. The curve is piecewise-linear and calibrated on typical
career shapes:

```
age ≤ 20:      0% consumed
age 23:        ~9%
age 25:       ~25%
age 27:       ~45%
age 30:       ~65%
age 33:       ~85%
age 36+:      ~95%
```

**Peak WAR is NOT age-adjusted** — a career-best peak season can still
be ahead of a 25-year-old.

---

## 6. Headline logic

Cumulative probabilities drive the headline, not the modal tier:

```
P(Elite+)    = P(Elite)
P(All-Star+) = P(Elite) + P(All-Star)
P(Starter+)  = P(All-Star+) + P(Starter)
P(MLBer)     = 1 − P(Bust)
```

If `P(MLBer) < 20%`, headline is "Unlikely MLBer". Otherwise walk from
the top tier down and return the FIRST whose cumulative probability
crosses its "Possible" threshold:

| Tier | Likely ≥ | Probable ≥ | Possible ≥ |
|---|---|---|---|
| Elite | 18% | 10% | 5% |
| All-Star | 30% | 18% | 10% |
| Starter | 45% | 25% | 15% |
| Platoon-Bench | 60% | 40% | 25% |

The function also returns the winning tier so the card can color the
headline text (gold Elite, orange All-Star, green Starter, grey Platoon,
red Unlikely).

---

## 7. Ensemble GBM

Alongside the comp model, a per-type gradient-boosting baseline is
fitted (`sklearn.ensemble.HistGradientBoostingClassifier`, one model per
dev stage). It predicts `is_mlber` and `is_star` directly from the
feature matrix.

At inference, if the GBM is present, its probabilities are linearly
blended with the comp model at `comp_weight = 0.7, gbm_weight = 0.3`.
The tier distribution is then re-scaled to match the blended
`P(MLBer)` and `P(Star)` while preserving the relative shape within
bands. Card tier probs reflect this blend.

Train: `cli fit-ensemble`. Stored at `data/models/{type}_gbm.pkl`.

---

## 8. Calibration

Isotonic regression fits `P(MLBer)` and `P(Star)` against empirical
outcomes on a holdout. Default holdout: drafts 2011–2015 (5 years
past `train_until=2010`), giving careers ~15+ years to play out.

Current status: fitted (`data/models/{type}_calibrator.pkl`) but NOT
enabled on cards by default — empirical holdout is still sensitive to
the 2011–2015 cohort's career trajectories. Run
`cli fit-calibration --train-until 2008` with a longer buffer once
more of the 2009–2014 Elite tails are resolved.

---

## 9. Card output

**Size:** 1080 × 1440 portrait (Twitter/X-friendly 3:4).
**Typography:** Inter sans + JetBrains Mono for tabular numerals.

### Sections (top → bottom)
1. **Bio band** — headshot (MLB Savant CDN), name, position, age, team,
   parent-org logo, height/weight, draft/signing info, MLB-debut chip
   if applicable.
2. **Headline row** (three columns):
   - Left: "CURRENT PROJECTION" label, big tier-colored headline
     ("Likely Elite"), comp-count + fit subtitle, drift chip
     ("↑ X WAR vs prior stage") when cohort delta ≥ 3 WAR.
   - Middle: two WAR tiles — `projected_career_war` and
     `projected_peak_war`.
   - Right: tier legend (Elite / All-Star / Starter / Platoon / Bust).
3. **Projection trajectory** — one stacked horizontal bar per dev stage,
   showing the tier distribution at that stage. Bottom row is the
   current stage, highlighted.
4. **Production** — year-by-year bars: raw (muted) underneath MiLBe
   (accent green) for each primary-league stint.
5. **Historical comps** — 3 closest comps with similarity %, tier
   chip, career WAR.
6. **Footer** — model version + content-address hash + render date.

### Affiliate logos
`MLB_TEAM_ID` has all 30 MLB clubs; `MILB_TO_PARENT` maps ~90 MiLB
affiliates (AAA, AA, A+, A, ACL, FCL) to their parent org so the logo
shows for minor-league prospects. Great Lakes Loons → Dodgers,
Worcester Red Sox → Red Sox, etc.

---

## 10. Production-history & delta tracking

Each card render appends a JSONL snapshot to
`data/projection_history.jsonl`:

```json
{"player_id": 123, "run_date": "2026-04-21",
 "career_war": 44.3, "peak_war": 7.1, "headline_tier": "Elite"}
```

At render time, we look up the most-recent prior snapshot for the
player (strictly before today) and compute the WAR delta. This gives
a second drift signal (run-over-run, rather than cross-stage) for
tracking model revisions.

---

## 11. Cohort drift

Within a single run we also compute a prospect's projection at the
STAGE BELOW the current one (Draft+2 for a Draft+3 prospect). If the
absolute difference in tier-Platoon-floor career WAR is ≥ 3 WAR, a
drift chip surfaces:

```
↑ 9.3 WAR vs Draft+4    (green, for positive)
↓ 2.1 WAR vs Draft+2    (red, for negative)
```

---

## 12. Trade value

Given the MC career-WAR bands, `value.py` estimates surplus value using
an industry-standard schedule:

```
Years 1–3 (pre-arb):   league min (~$760K–$880K)
Years 4–6 (arb):       0.30 / 0.60 / 0.80 × FA rate × year-WAR
Years 7+  (FA):        FA rate × year-WAR  (surplus = 0)
```

Default `FA rate = $10M/WAR`. The total expected surplus includes:

1. **Cost-controlled surplus** for years 1–6 (expected value from
   P25/P50/P75 blend).
2. **Qualifying-offer value** if year-6 WAR ≥ 2.0 (50% confidence
   weighting on accept/decline).
3. **Extension surplus** (approx. 30% of expected surplus as a typical
   pre-FA extension premium).

Anthony's current valuation: $95M cost-controlled + $2.6M QO + $28.6M
extension ≈ **$126M total expected**.

---

## 13. Validation

Walk-forward: train on drafts ≤ 2015 with `min_years_matured=0`,
holdout 2016–2019. Latest numbers (Statcast-excluded comp features):

| metric | hitter | pitcher |
|---|---|---|
| P(MLBer) AUC | 0.931 | 0.889 |
| P(Star) AUC | 0.949 | 0.889 |
| Career WAR RMSE | 4.7 | 4.0 |
| Career WAR MAE | 2.8 | 2.4 |

Reported by `cli validate`; report written to
`data/validation/walk_forward.md`.

---

## 14. Known limitations

- **NPB/KBO/CPBL/Cuban** data is not ingested. International signees
  (Murakami, Suzuki, Gurriel) are projected only from their post-MLB-
  signing body of work. `intl_loader.py` provides a CSV-ingest path
  ready to be populated.
- **Injury data** schema is present (`PlayerInjury`) but not populated.
  Injury-shortened starters like Jimmy Nelson / Brandon Beachy get
  labeled Platoon in the pool rather than "injured Starter".
- **Calibration not default** — see §8.
- **Pre-draft model** (`PreDraftModel`) is scaffolded for Draft+0
  projections but not wired into the live card pipeline.
- **Draft position** could be a stronger signal than we currently use;
  `draft_pick_log` only appears in the pre-draft model, not in the
  main comp model.

---

## 15. Change log

- **v1.1** (current) — Statcast ingest, ensemble GBM, tier-conditional
  WAR with EB shrinkage, age adjustment, cohort drift + run-over-run
  drift, hitter/pitcher tier-threshold split, expanded MiLB affiliate
  map, Inter typography, silhouette fallback.
- **v1.0** — Initial per-(league, season) MiLBe engine, comp-based
  tier projections, portrait prospect card.
