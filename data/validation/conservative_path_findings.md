# Conservative path — distributional WAR + catcher gap diagnosis

Generated: 2026-05-19.

Scoped two minor-risk improvements after Paths A+B closed the
calibrator + comp-distance weight audits.

## Distributional WAR — surfaced (shipped)

**What changed.** Most of the plumbing was already there:
``model.CompModel.project`` computes ``career_war_bands`` (p10 /
p25 / p50 / p75 / p90) and ``career_war_samples`` (500 sampled
careers from the comp-weighted distribution) per projection. Cards
render the density. The single-prospect view on the rankings page
shows a comp histogram with shaded p10-p90 band.

What was missing: the **prospects table** — the workhorse list view
— only surfaced the mean ``projected_career_war``. A "projected
8 WAR" headline with p10=0 / p90=22 (bust-or-star bimodal) hides
behind the same number as p10=6 / p90=11 (tight comp distribution).

**Files touched:**
- ``app_data.py``: ``_calibrated_predict_prospects`` now outputs
  ``career_war_p10`` / ``p50`` / ``p90`` + the peak equivalents on
  every row.
- ``pages/rankings.py``: ``career_war_p10`` and ``career_war_p90``
  added to default visible columns next to the mean. Column-level
  help text added explaining what the spread means and when it's
  load-bearing (bimodal vs tight comps).
- ``cli.py``: top-N CSV output gets the six new columns.

**Examples from a 20-row sample (player_id=2 at multiple stages):**

| dev_stage | mean | p10 | p50 | p90 |
|---|---|---|---|---|
| Draft+0 | 11.8 | 0.0 | 4.8 | 33.0 |
| Draft+1 | 14.5 | 0.0 | 11.5 | 35.8 |
| Draft+5+ (other) | 3.0 | -1.9 | 0.6 | 10.9 |

The Draft+0 row shows the bimodality the mean obscures: half the
comps deliver near-zero, the other half include 30+ WAR ceiling
careers. The Draft+5+ row shows the mean=3.0 is misleading — the
median is 0.6 and only the long upside tail (p90=10.9) rescues the
expected value.

**No AUC change** — the underlying projection is unchanged. This
is a *surface* change for honesty / interpretability.

## Per-position catcher model — NOT shipped

**Hypothesis (from the philosophy-of-improvements discussion):**
stratified validation showed catcher P(MLBer) AUC lagging other
position groups by ~0.05-0.07. A per-position CompModel split
(catcher-only pool) might close the gap.

**Measured post-Path-B position-stratified honest e2e
(as_of=2018, n=3,444 hitters):**

| position | n | MLBer base | Star base | P(MLBer) AUC | P(Star) AUC | WAR RMSE |
|---|---|---|---|---|---|---|
| ALL | 3,444 | 5.20% | 0.99% | 0.9219 | 0.9852 | 2.522 |
| C   |   577 | 2.43% | 0.17% | **0.8745** | 0.9913 | 1.615 |
| CI  |   706 | 6.66% | 1.27% | 0.9193 | 0.9872 | 2.675 |
| MI  |   818 | 3.06% | 0.49% | **0.9469** | 0.9991 | 1.790 |
| OF  | 1,343 | 6.92% | 1.49% | 0.9212 | 0.9767 | 3.079 |

**Decision: not implementing the split.** Two reasons:

1. **Path B's biggest win was *removing* position weights from the
   kNN distance** (+0.002 P(MLBer), +0.001 P(Star), −3.4% WAR RMSE).
   That worked because cross-position comps gave each prospect more
   informative neighbors, and the per-(level_rank, position_group)
   Platt calibrator (Path A) absorbed the position-specific tier
   rate adjustment downstream. A per-position kNN split would
   force catchers back to catcher-only comps and re-introduce the
   over-restriction Path B just removed.

2. **The catcher gap is most likely a data limit.** Catcher fWAR
   is dominated by defensive contribution (framing especially —
   ~15% of total catcher fWAR in modern MLB). We have **zero MiLB
   catcher defensive metrics**. No amount of model architecture
   fixes a feature-availability gap. The catcher gap unblocks only
   with paid MiLB catcher defensive data.

**Documented as known limitation #6** in CLAUDE.md's "Active known
limitations" section.

## What didn't change

- AUCs, calibrator, GBM, feature weights — no model changes.
- Card rendering — already had density plots.
- Single-prospect rankings view — already had p10-p90 histogram.

## Files touched

- `src/diamond_projections/app_data.py` — 6 new columns per row.
- `pages/rankings.py` — default cols + per-column help text.
- `src/diamond_projections/cli.py` — top-N CSV columns.
- `CLAUDE.md` — conservative-path section + known limitation #6.
