# International league coverage audit

**Date:** 2026-04-20
**Task:** #41 — Verify NPB/KBO/international MiLBe factors are in a sane range.

## Summary

**Our database has almost no foreign professional league data.** The only
non-MLB-affiliated league we carry is the Mexican League; NPB, KBO, CPBL,
and Cuban National Series are all missing. Players who spent time in
those leagues before signing with MLB orgs enter our database only with
their MLB-org stats.

## What we do have

| League | Seasons (rows) | 2025 batting factor | 2025 pitching factor |
|---|---|---|---|
| Mexican League | 13,205 | 0.641 | 1.534 |
| Dominican Summer League | 32,501 | ~0.45 | ~2.2 |

Mexican League factors are plausible: 0.64 wOBA translation is on par with
AA-level US MiLB (Eastern League ~0.70, Texas League ~0.68). The 1.53
pitching factor (FIP multiplier) matches published rough estimates that
put Mexican League offense roughly AA-equivalent.

## What we're missing

**NPB (Nippon Professional Baseball)**: 0 rows. This matters for players
like Murakami (ingested as a 2026 MLB player via the White Sox row we
have, but his 2016-2025 NPB career isn't in our data). His projection
from our model is based on essentially a single 2026 PA sample plus
imputation — it's misleading to report a Likely Elite on him until we
ingest his NPB history.

**KBO (Korea Baseball Organization)**: 0 rows. Same issue for Korean
imports.

**CPBL (Taiwan)**: 0 rows.

**Cuban National Series**: 0 rows. Cuban defectors (Yulieski Gurriel et
al.) enter our data only as MLB players.

## Published-research sanity reference

Historical MiLBe-style factors (batting wOBA translation to MLB) from
public baseball analytics:

- **NPB**: ~0.85–0.90 (slightly below AAA — NPB plays at roughly AAA-to-MLB
  level)
- **KBO**: ~0.75–0.80 (roughly AA-equivalent)
- **CPBL**: ~0.65 (roughly A+-to-AA)
- **Liga Mexicana** (our "Mexican League"): ~0.65 (AA-equivalent) — our
  0.641 factor matches ✓
- **Cuban National Series**: variable; most estimates ~0.70-0.75

So when we do ingest international leagues, we should expect our
network-estimated factors to land in these ranges. If they're far off, we
likely have a data contamination bug.

## Implication for current rankings

Players in our top rankings who have significant pre-MLB international
careers may be under-informed:

- Munetaka Murakami (top-10 projection) — our projection is based only
  on his 2026 MLB AL row. His NPB body of work (a 56-HR triple crown,
  among others) isn't factored in. The model is right that "23-year-old
  who just debuted with elite power" projects well, but the confidence
  interval should be wider than we show.
- Seiya Suzuki — similar, though he has enough MLB tenure now that
  post-signing stats dominate.

## Follow-ups

1. **Ingest NPB/KBO/CPBL stats** from public sources (sportsref / NPB
   official / KBO official). Would require a new scraper.
2. **Estimate international factors** using players who played in both
   NPB (or KBO) and MLB in consecutive years (the network method). Small
   transition samples (~20-50 players) but workable.
3. **Flag international-signee projections** on the card when the model
   can't see pre-MLB stats (comp fit is already "Low" for these
   players, which is correct).
