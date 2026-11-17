"""WTS-style comp-based projection engine.

For each prospect at each development stage, find the most similar historical
prospects (who have KNOWN career outcomes) at the same dev stage. Build tier
probabilities as a similarity-weighted vote over those comps' outcomes.

Tier definitions (based on career WAR):
    Elite         : career_war >= 30
    All-Star      : 15 <= career_war < 30
    Starter       : 5  <= career_war < 15
    Platoon-Bench : 1  <= career_war < 5
    Bust          : didn't meet MLBer threshold

A prospect's projection is:
    Prob(tier T) = sum(w_i * 1[comp_i.tier == T]) / sum(w_i)
    where w_i = similarity_i ^ similarity_power.

The "headline" projection combines the top tiers into a short sentence like
"Likely Starter", "Possible All-Star", or "Unlikely MLBer".
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from diamond_projections.config import MODEL_DIR


def model_version_hash(player_type: str = "hitter") -> str:
    """Short content-addressed hash of the live model configuration.

    Covers feature columns + feature weights + tier thresholds so any
    card rendered can be traced back to the exact model setup.
    """
    import hashlib
    parts = [
        "v2",
        player_type,
        ",".join(HITTER_COMP_FEATURES if player_type == "hitter"
                 else PITCHER_COMP_FEATURES),
        str(sorted((HITTER_FEATURE_WEIGHTS if player_type == "hitter"
                    else PITCHER_FEATURE_WEIGHTS).items())),
        str(sorted(TIER_CAREER_THRESHOLDS_HITTER.items())),
        str(sorted(TIER_PEAK_THRESHOLDS_HITTER.items())),
        str(sorted(TIER_CAREER_THRESHOLDS_PITCHER.items())),
        str(sorted(TIER_PEAK_THRESHOLDS_PITCHER.items())),
    ]
    blob = "||".join(parts).encode()
    return hashlib.sha1(blob).hexdigest()[:8]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tier definitions
# ---------------------------------------------------------------------------
# Ordered from worst to best.
TIERS = ["Bust", "Platoon-Bench", "Starter", "All-Star", "Elite"]
TIER_RANK = {t: i for i, t in enumerate(TIERS)}

# Two-signal tier thresholds: use career OR peak-season WAR. Peak
# captures ceiling when healthy (critical because our career_war proxy
# under-estimates many established MLBers — Ichiro shows 0.2 career
# WAR with a career-high peak of 2.7 in our proxy). A player qualifies
# for a tier if EITHER signal clears its threshold.
#
# Hitters and pitchers use different thresholds because pitcher careers
# are shorter and more injury-truncated — with hitter-level thresholds
# the Elite pitcher pool was only 161 players vs 691 for hitters. The
# pitcher thresholds here expand that pool so elite-projected pitcher
# prospects have enough comps to match against.
TIER_CAREER_THRESHOLDS_HITTER = {
    "Platoon-Bench": 0.5,
    "Starter": 4.0,
    "All-Star": 12.0,
    "Elite": 25.0,
}
TIER_PEAK_THRESHOLDS_HITTER = {
    "Platoon-Bench": 1.0,
    "Starter": 2.5,
    "All-Star": 4.0,
    "Elite": 5.5,
}
TIER_CAREER_THRESHOLDS_PITCHER = {
    "Platoon-Bench": 0.5,
    "Starter": 3.5,
    "All-Star": 10.0,
    "Elite": 20.0,
}
TIER_PEAK_THRESHOLDS_PITCHER = {
    "Platoon-Bench": 1.0,
    "Starter": 2.5,
    "All-Star": 3.8,
    "Elite": 5.0,
}

# Position-adjusted hitter thresholds (Step 3). Catchers and middle
# infielders get lower bars because positional value compresses their
# WAR ladder — a catcher accumulating 12 career WAR is a quality
# everyday player, while a 12-WAR DH is a platoon bat. The "OF"
# numbers match the default; "C"/"MI" shift down, "CI" up.
# Multipliers applied to career thresholds (peak follows in lock-step
# with a smaller delta because peak season WAR already absorbs some
# positional adjustment via the FanGraphs scale).
_HITTER_POS_CAREER_MULT = {
    "C":  0.65,   # 4.0 → 2.6, 12 → 7.8, 25 → 16.25
    "MI": 0.85,   # 4.0 → 3.4, 12 → 10.2, 25 → 21.25
    "OF": 1.00,   # default
    "CI": 1.10,   # 4.0 → 4.4, 12 → 13.2, 25 → 27.5
}
_HITTER_POS_PEAK_MULT = {
    "C":  0.85,
    "MI": 0.95,
    "OF": 1.00,
    "CI": 1.05,
}

# Back-compat aliases (older tests import these).
TIER_CAREER_THRESHOLDS = TIER_CAREER_THRESHOLDS_HITTER
TIER_PEAK_THRESHOLDS = TIER_PEAK_THRESHOLDS_HITTER


def _hitter_thresholds_for_position(
    position_group: str | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Position-scaled (career_thr, peak_thr) for hitters."""
    pg = (position_group or "OF").upper()
    cmult = _HITTER_POS_CAREER_MULT.get(pg, 1.0)
    pmult = _HITTER_POS_PEAK_MULT.get(pg, 1.0)
    career = {k: v * cmult for k, v in TIER_CAREER_THRESHOLDS_HITTER.items()}
    peak = {k: v * pmult for k, v in TIER_PEAK_THRESHOLDS_HITTER.items()}
    return career, peak


def tier_from_outcome(
    is_mlber: bool,
    career_war: float,
    peak_season_war: float = 0.0,
    player_type: str = "hitter",
    position_group: str | None = None,
) -> str:
    """Assign a comp's career tier using the better of career or peak WAR.

    Separate hitter / pitcher thresholds are applied. For hitters,
    ``position_group`` (C/MI/CI/OF) further scales the thresholds:
    catchers and MIs get lower bars (positional value), CIs get
    higher (no positional value). When ``position_group`` is None
    or unknown, the default hitter thresholds apply.
    """
    if player_type == "pitcher":
        career_thr = TIER_CAREER_THRESHOLDS_PITCHER
        peak_thr = TIER_PEAK_THRESHOLDS_PITCHER
    else:
        career_thr, peak_thr = _hitter_thresholds_for_position(position_group)

    war = float(career_war or 0.0)
    peak = float(peak_season_war or 0.0)

    if war >= career_thr["Elite"] or peak >= peak_thr["Elite"]:
        return "Elite"
    if war >= career_thr["All-Star"] or peak >= peak_thr["All-Star"]:
        return "All-Star"
    if war >= career_thr["Starter"] or peak >= peak_thr["Starter"]:
        return "Starter"
    if (is_mlber
            or war >= career_thr["Platoon-Bench"]
            or peak >= peak_thr["Platoon-Bench"]):
        return "Platoon-Bench"
    return "Bust"


# ---------------------------------------------------------------------------
# Feature sets for comp matching
# ---------------------------------------------------------------------------
HITTER_COMP_FEATURES = [
    # Age-adjusted milbe_wOBA replaces raw — see features.py for the
    # adjustment formula. The kNN matches on developmental-premium-
    # adjusted production so a 19yo's modest .230 at AA is comp'd to
    # typical-age elite producers, not typical-age busts.
    "age_adjusted_milbe_woba",
    "k_pct",
    "bb_pct",
    "iso",
    "babip",
    "hr_rate",
    # Speed (2026-11-16): steals per time on first base and steal success.
    # Walk-forward (four prospect cohorts, each scored with the stack fit on
    # the others): hitter 7-yr RMSE 2.2121 -> 2.2051, lower in all four.
    "sb_rate",
    "sb_success",
    # Dev-stage deltas: how a prospect moved vs their prior stage. NaN
    # for Draft+0 rows (no prior), median-imputed per stage at fit time.
    "milbe_woba_delta",
    "k_pct_delta",
    "bb_pct_delta",
    "age_vs_level",
    "highest_level_rank",
    "is_catcher",
    "is_middle_if",
    "is_corner",
    "is_outfielder",
    "height_inches",
    "weight_lbs",
    "is_international",
    # Phase C: age at first pro season. 17yo (DSL signing) vs 22yo
    # (college draft) at Draft+0 are very different cohorts; this
    # feature gives the comp distance a way to keep them separate
    # without relying on is_international alone.
    "signed_age",
    # Scouting grades — nullable, imputed by median per dev stage.
    # ``fv_blend`` is the mean of populated FG and Pipeline FVs.
    # Used instead of two separate columns because pipeline_fv has
    # 0% coverage in the historical pool — separate columns would
    # median-impute pipeline_fv to a uniform value across the pool,
    # neutralizing its differentiation power. Blending preserves
    # fg_fv's 30% pool coverage as the dominant signal while
    # admitting Pipeline data where both exist.
    "fv_blend",
    "hit_future", "raw_future", "game_future",
    "spd_future", "fld_future",
    # Signing-bonus signal — log1p($) from the Player.signing_bonus
    # column populated by ``bonus_backfill``. Heavy stage-decay
    # weighting (see STAGE_WEIGHT_MULTIPLIERS) so it dominates at
    # Draft+0 / Draft+1 (when there's no pro signal yet) and fades
    # out by Draft+5+ (where mature pro stats own the projection).
    # Coverage on historical pool is ~32% so missing values
    # median-impute per stage at fit time.
    "signing_bonus_log",
    # Sample-size signal — log1p(total_pa) at the dev_stage. Heavy
    # weight at Draft+0/+1 routes thin-sample prospects to
    # thin-sample comps, where rate-stat noise has similar variance.
    # Step 1d of model overhaul (2026-05-06).
    "sample_pa_log",
    # Defensive-position signals (Step 4). pos_def_value separates
    # SS-stickers from 2B-only MIs, CF from corner OF, etc. — within-
    # group differentiation that the boolean position flags miss.
    # position_stickiness captures defensive certainty (1.0 = single
    # position all stage, 0.4 = bouncing around).
    "pos_def_value",
    "position_stickiness",
    # Injury history (cumulative through dev_stage year). Hitter
    # signal is weaker than pitcher (most hitter careers aren't
    # injury-limited), but persistent IL exposure correlates with
    # downside. Pre-2010 pool gets zero-filled — same value across
    # cohort, so kNN treats them as equivalent on this axis.
    "injury_il_days_career",
    "injury_il_count_career",
    # NOTE: Statcast columns are in the feature DataFrame (available
    # to card display and the GBM ensemble) but DELIBERATELY NOT in
    # the comp-distance set — pre-2016 pool has no Statcast data and
    # the NaN → median-impute creates an artificial similarity gap
    # between modern holdout rows and imputed historicals, which
    # collapsed hitter P(MLBer) AUC from 0.95 → 0.52. The GBM picks
    # up Statcast signal properly through tree-based imputation.
]

PITCHER_COMP_FEATURES = [
    # Age-adjusted milbe_fip / milbe_kbb (see features.py). Same logic
    # as the hitter side — credits young-for-level prospects' developmental
    # premium so the kNN finds appropriate comps.
    "age_adjusted_milbe_fip",
    "age_adjusted_milbe_kbb",
    "k_pct",
    "bb_pct",
    "hr_per_9",
    # Dev-stage deltas (see hitter allowlist).
    "milbe_fip_delta",
    "milbe_kbb_delta",
    "k_pct_delta",
    "bb_pct_delta",
    "age_vs_level",
    "highest_level_rank",
    "height_inches",
    "weight_lbs",
    "is_starter",
    # Step 8.3: continuous SP fraction. Lighter weight than the
    # binary is_starter flag — discriminates within-class (80%-SP
    # vs 50%-SP swingman) without overriding the starter/reliever
    # split that is_starter already enforces.
    "sp_fraction",
    "is_international",
    # Phase C: see HITTER_COMP_FEATURES note.
    "signed_age",
    # Scouting grade — nullable, imputed by median per dev stage.
    # fb_grade / cmd_grade are in the schema but not yet populated by our
    # ingestion, so they're omitted until data is available.
    # ``fv_blend`` mean of FG + Pipeline FVs (see HITTER comment).
    "fv_blend",
    # Signing-bonus signal (see HITTER_COMP_FEATURES note).
    "signing_bonus_log",
    # Sample-size signal — see HITTER_COMP_FEATURES note. log1p(total_ip).
    "sample_ip_log",
    # Injury history (cumulative through dev_stage year). Pitchers'
    # careers are dominated by injury attrition — TJ history is the
    # single strongest "this comp's outcome is weighted by injury
    # luck" indicator we have. Heavy weight on tj_history; lighter
    # on aggregate IL counts.
    #
    # NOTE: ``injury_recent_il_days`` and ``injury_recent_arm_count``
    # are computed at feature-build time but DELIBERATELY NOT in the
    # comp-distance set. The historical pool's injury data starts at
    # 2010, so pre-2010 comps look "healthy" (zero recent IL) by
    # construction — adding recent-window features creates a coverage
    # asymmetry that regressed pitcher P(MLBer) AUC by 0.014 in
    # walk-forward (2026-05-07 test). Cumulative tj_history already
    # captures recent-TJ prospects (TJ flag fires immediately), so
    # the additional recent signal mostly amplified noise.
    "injury_tj_history",
    "injury_arm_injury_count",
    "injury_il_days_career",
    "injury_il_count_career",
    # Statcast pitcher columns available in the DataFrame (card + GBM)
    # but excluded from distance for the same reason as hitter Statcast.
]

# Weights on standardized features — emphasize MiLBe production, age, level.
HITTER_FEATURE_WEIGHTS = {
    "age_adjusted_milbe_woba": 3.0,
    "k_pct": 1.5,
    "bb_pct": 1.5,
    "iso": 1.0,
    "babip": 0.5,
    "hr_rate": 1.0,
    "sb_rate": 1.0,
    "sb_success": 0.5,
    # Trajectory features — lightweight; they're noisy at small stage
    # gaps but capture genuine developmental signal when available.
    "milbe_woba_delta": 0.8,
    "k_pct_delta": 0.5,
    "bb_pct_delta": 0.5,
    # Bumped 2.5 -> 4.0 (Top-100 alignment audit, 2026-05-07).
    # The Top 100 disagreement-with-MLB-Pipeline analysis showed teen
    # international amateurs at A+/AA (Made, De Vries, Walcott — MLB
    # ranks #2/#3/#4) were ranking outside our top 100 because the
    # comp k-NN found busty older comps with similar milbe_wOBA. The
    # age_vs_level signal is the single strongest separator between
    # "17yo at AA" (rare and predictive) and "23yo at AA" (typical bust
    # cohort), and 2.5 weight wasn't enough to outrank milbe_wOBA's 3.0.
    "age_vs_level": 4.0,
    # Level rank serves two purposes — encoding competition difficulty
    # (already captured by milbe_woba) AND enforcing apples-to-apples
    # comp matching by level. We tried reducing this to 2.0 to remove
    # the first-purpose double-count, but that cost 0.026 AUC MLBer on
    # the hitter walk-forward — the comp-matching role dominates. Stays
    # at 3.5 for hitters.
    "highest_level_rank": 3.5,
    # Position weights — set to 0 in Path B (shipped 2026-05-19) after the
    # per-position calibrator (Path A) made these redundant. The Path A
    # calibrator fits Platt curves per (level_rank, position_group) so
    # position-specific tier rates are modeled downstream. Holding the
    # position weights at 0 in the k-NN distance lets each prospect match
    # to a broader, more diverse comp pool (not just same-position
    # historicals), with position-correctness restored at calibration.
    # Honest-e2e holdout impact (as_of=2018): P(MLBer) AUC +0.002,
    # P(Star) AUC +0.001, **Career WAR RMSE −0.089 (−3.4% relative)**.
    "is_catcher":     0.0,
    "is_middle_if":   0.0,
    "is_corner":      0.0,
    "is_outfielder":  0.0,
    "height_inches": 0.3,
    "weight_lbs":    0.3,
    # Bumped from 0.2 to 0.7 (Phase C). With foreign-pro vets
    # removed from the model, ``is_international`` now cleanly
    # identifies Latin / Asian amateur signings (DSL-debut path).
    # Higher weight routes them to other amateur-signed comps over
    # comparable-age domestic draftees, where the development
    # trajectory differs (DSL→A vs HS→Rookie→A).
    "is_international": 0.7,
    # Phase C: signed_age — moderate weight. Differentiates 17yo
    # DSL signings, 18yo HS draftees, 21-22yo college draftees.
    "signed_age": 1.5,
    # Scouting grades. Lightweight so they nudge rather than dominate —
    # pre-2015 historical pool has no FV data (imputed), so heavy weights
    # artificially push Anthony-type prospects toward recent, still-
    # developing comps rather than matured 2005-2015 ones.
    # Single fv_blend at the combined weight of the prior fg_fv +
    # pipeline_fv pair. Sum-equivalent rather than 1.0 because the
    # blend now carries both sources' information in one feature.
    "fv_blend": 2.0,
    # Scouting-tool weights doubled (Top-100 alignment audit follow-up,
    # 2026-05-07). The De-Paula-class gap (tools-heavy teen prospects
    # ranked low by us, high by MLB Pipeline) is partially because raw
    # tool grades got under-weighted vs production. FG's Game/Raw 70
    # for De Paula was barely registering. Doubled here; stage
    # multipliers in STAGE_WEIGHT_MULTIPLIERS still decay at Draft+5+.
    "hit_future": 0.8,
    "raw_future": 0.6,
    "game_future": 0.6,
    "spd_future": 0.4,
    "fld_future": 0.4,
    # Injury history weights. Lighter than pitcher because hitter
    # outcomes are less injury-dominated. log-scale on the day count
    # would be cleaner but keep raw for now and rely on the
    # standardize-then-weight pipeline to handle the magnitude.
    "injury_il_days_career": 0.5,
    "injury_il_count_career": 0.3,
    # Signing-bonus base weight (Tier 6D #22). Modest baseline; heavy
    # stage-decay multiplier at Draft+0/+1 in STAGE_WEIGHT_MULTIPLIERS.
    "signing_bonus_log": 1.0,
    # Sample-size base weight (Step 1d). Heavy stage decay so it
    # only matters at Draft+0/+1 — by Draft+3 the pro stats themselves
    # carry the volume signal.
    "sample_pa_log": 1.0,
    # Step 4 defensive-position weights. Modest baseline — heavy
    # weight at later stages where defensive home is settled.
    "pos_def_value": 1.5,
    "position_stickiness": 1.0,
    # Statcast weights removed — columns no longer in HITTER_COMP_FEATURES.
    # Available on feature rows for card display and the GBM ensemble.
}

PITCHER_FEATURE_WEIGHTS = {
    # Bumped 2.0 → 3.0 (Path B, 2026-05-19). Honest e2e sweep showed
    # 3.0 was Pareto-optimal — P(MLBer) AUC +0.0015, Career WAR RMSE
    # −0.026, slight P(Star) regression −0.002 (within bootstrap noise).
    "age_adjusted_milbe_fip": 3.0,
    "age_adjusted_milbe_kbb": 1.5,   # secondary signal, weighted slightly below FIP
    "k_pct": 2.0,
    "bb_pct": 2.0,
    "hr_per_9": 1.0,
    # Trajectory deltas (see hitter weights).
    "milbe_fip_delta": 0.8,
    "milbe_kbb_delta": 0.6,
    "k_pct_delta": 0.5,
    "bb_pct_delta": 0.5,
    # Bumped 2.5 -> 3.5 (Top-100 alignment audit, 2026-05-07). Pitcher
    # equivalent of the hitter age_vs_level bump. Slightly more modest
    # since pitcher development trajectories are noisier than hitter.
    "age_vs_level": 3.5,
    # Pitcher fit was less sensitive to this — reduction from 3.5 to
    # 2.0 cost only 0.010 AUC MLBer, gained 0.012 AUC Star and 0.6
    # WAR RMSE. Kept at 2.0 for pitchers.
    "highest_level_rank": 2.0,
    "height_inches": 0.3,
    "weight_lbs": 0.3,
    # Heavy is_starter weight forces starters to comp to starters and
    # relievers to relievers (their tier outcomes differ substantially —
    # starters have higher WAR ceiling, relievers higher floor).
    "is_starter": 4.0,
    # Continuous SP fraction (Step 8.3) — modest weight, lighter than
    # the binary is_starter so SP/RP populations aren't double-counted.
    "sp_fraction": 1.0,
    # Phase C: bumped 0.2 → 0.7. See HITTER_FEATURE_WEIGHTS comment.
    "is_international": 0.7,
    # Phase C: signed_age — see HITTER_FEATURE_WEIGHTS comment.
    "signed_age": 1.5,
    # Single fv_blend (see HITTER_FEATURE_WEIGHTS comment).
    "fv_blend": 2.0,
    # Signing-bonus base weight (Tier 6D #22). Same logic as hitter.
    "signing_bonus_log": 1.0,
    # Sample-size base weight (Step 1d). See hitter comment.
    "sample_ip_log": 1.0,
    # Injury history weights. tj_history is the heaviest single
    # injury signal — TJ surgery is a major career-trajectory inflection
    # for pitchers. Arm-injury count captures the broader
    # shoulder/elbow/forearm pattern. il_days/il_count are background
    # exposure signals.
    "injury_tj_history": 2.5,
    "injury_arm_injury_count": 1.5,
    "injury_il_days_career": 0.5,
    "injury_il_count_career": 0.5,
    # Statcast pitcher weights removed (see hitter comment).
}


def _feature_cols(player_type: str) -> list[str]:
    return HITTER_COMP_FEATURES if player_type == "hitter" else PITCHER_COMP_FEATURES


def _feature_weights(player_type: str) -> dict[str, float]:
    return HITTER_FEATURE_WEIGHTS if player_type == "hitter" else PITCHER_FEATURE_WEIGHTS


# ---------------------------------------------------------------------------
# Adaptive per-stage weight multipliers
# ---------------------------------------------------------------------------
# At Draft+0 a prospect has no meaningful pro stats — weighting MiLBe
# wOBA as 3.0 is actually noise-amplifying. Weighting draft-position
# signals more heavily gives sharper comp matches. At Draft+3+ the
# pro stats are informative — up-weight them and de-emphasize draft
# signals (which are stale by then).
STAGE_WEIGHT_MULTIPLIERS: dict[str, dict[str, float]] = {
    "Draft+0": {
        "age_adjusted_milbe_woba": 0.5,      "age_adjusted_milbe_fip": 0.5,
        "k_pct": 0.6,           "bb_pct": 0.6,
        "iso": 0.6,             "babip": 0.5,
        "hr_rate": 0.6,         "hr_per_9": 0.6,
        # Was 0.8x (down-weighted at Draft+0). Lift to 1.2x since at
        # Draft+0 the prospect's pro stats are thin and age-vs-level is
        # one of the few strong signals available.
        "age_vs_level": 1.2,
        "highest_level_rank": 0.8,
        "fv_blend": 1.8, "hit_future": 1.6,
        "raw_future": 1.5,      "game_future": 1.5,
        # Bonus signal is at peak informativeness pre-debut: it
        # encodes the team's collective scouting view at draft time.
        "signing_bonus_log": 1.8,
        # Sample size matters most at Draft+0 — a college bat with
        # 50 PA at FCL is in a different population than a high-
        # school bat with 200 PA across two stints.
        "sample_pa_log": 2.5,   "sample_ip_log": 2.5,
        # Defensive home isn't settled at Draft+0/+1 — players
        # routinely shuffled across positions before they prove a
        # defensive home. Per-stage walk-forward showed weights of
        # 0.5/0.7 at these stages produced *negative* signal (k-NN
        # was matching prospects to comps with similar shuffle
        # patterns rather than similar talent). Off until Draft+2.
        "pos_def_value": 0.0,   "position_stickiness": 0.0,
    },
    "Draft+1": {
        "age_adjusted_milbe_woba": 0.85,     "age_adjusted_milbe_fip": 0.85,
        "fv_blend": 1.4, "hit_future": 1.2,
        "signing_bonus_log": 1.4,
        "sample_pa_log": 1.8,   "sample_ip_log": 1.8,
        "pos_def_value": 0.0,   "position_stickiness": 0.0,
    },
    "Draft+2": {
        # Mostly neutral — pro stats and scouting both informative
        "signing_bonus_log": 1.0,
        "sample_pa_log": 1.0,   "sample_ip_log": 1.0,
        "pos_def_value": 1.0,   "position_stickiness": 1.0,
    },
    "Draft+3": {
        "age_adjusted_milbe_woba": 1.15,     "age_adjusted_milbe_fip": 1.15,
        "highest_level_rank": 1.15,
        "fv_blend": 0.8,
        "signing_bonus_log": 0.7,
        # By Draft+3 sample sizes have largely converged; pro rate
        # stats themselves carry the volume signal implicitly.
        "sample_pa_log": 0.5,   "sample_ip_log": 0.5,
        # Defensive home is settled by Draft+3 — peak informativeness.
        "pos_def_value": 1.3,   "position_stickiness": 1.2,
    },
    "Draft+4": {
        "age_adjusted_milbe_woba": 1.25,     "age_adjusted_milbe_fip": 1.25,
        "highest_level_rank": 1.25,
        "fv_blend": 0.6, "hit_future": 0.6,
        "signing_bonus_log": 0.5,
        "sample_pa_log": 0.3,   "sample_ip_log": 0.3,
        "pos_def_value": 1.4,   "position_stickiness": 1.3,
    },
    "Draft+5+": {
        "age_adjusted_milbe_woba": 1.30,     "age_adjusted_milbe_fip": 1.30,
        "highest_level_rank": 1.30,
        "fv_blend": 0.5, "hit_future": 0.5,
        # By Draft+5+ the bonus is stale — pro stats own the projection.
        "signing_bonus_log": 0.3,
        "sample_pa_log": 0.2,   "sample_ip_log": 0.2,
        "pos_def_value": 1.5,   "position_stickiness": 1.4,
    },
}


# Per-feature asymmetric comp-distance penalties (see find_comps).
# Each entry is ``(feature_col, factor, worse_when_comp_is)`` where:
#   - ``factor > 1.0`` multiplies the L2 contribution of that column
#     when the comp falls on the "worse" side of the prospect's value.
#   - ``worse_when_comp_is`` ∈ {"below", "above"}: "below" means the comp's
#     value being LOWER than the prospect's is the bad direction (e.g.,
#     less sample size = noisier outcome label); "above" means the comp's
#     value being HIGHER is bad (e.g., higher FIP delta = worse trajectory).
#
# Tuned per-type on walk-forward as_of=2018. The general intuition: when
# the comp is "worse" along a dimension where the prospect is "better,"
# the comp's career outcome may be less applicable as a projection target.
_ASYMM_PENALTIES_BY_TYPE: dict[str, list[tuple[str, float, str]]] = {
    # Hitter trajectory deltas tested symmetric — all variants within
    # bootstrap noise on honest e2e (2026-05-19 sweep, as_of=2018);
    # keeping hitter symmetric across the board.
    "hitter":  [],
    "pitcher": [
        # Trajectory deltas — a comp on a worse trajectory than the
        # prospect is a less applicable outcome match (the prospect is
        # plausibly NOT on the comp's path). Each contributes ~+0.002
        # P(Star) AUC on the honest e2e holdout (drop-one tests
        # 2026-05-19). FIP delta tested at factor=2.0 "above" but
        # regressed both AUCs alone, so it's omitted.
        ("milbe_kbb_delta", 2.0, "below"),
        ("bb_pct_delta",    2.0, "above"),
        ("k_pct_delta",     1.5, "below"),
        # ``sample_ip_log`` was previously included at factor=2.5 below
        # but the 2026-05-19 honest e2e sweep showed it carries no
        # signal (drop-one cost: 0.0001 P(Star) AUC). Removed in favor
        # of a simpler distance.
    ],
}


# Current-year-thin override (V1, 2026-05-25). For prospects whose
# latest stage is in the current target year (e.g., 2026) AND whose
# current-year sample is below the "settled" threshold, bump the
# ``sample_pa_log`` / ``sample_ip_log`` weight back up so the k-NN
# matches them to thin-sample comps regardless of their stage's
# default schedule. Goal: dampen April-June projection jumpiness
# where a 60-PA mid-season sample produces noisy rate stats and
# the model otherwise treats those rates as fully real. Override
# is gated on (year, current_year_pa/ip) — historical holdout rows
# (year < target_year) never trigger it, so headline walk-forward
# AUC is unchanged.
_CURRENT_YEAR_THIN_PA = 250.0
_CURRENT_YEAR_THIN_IP = 60.0
_CURRENT_YEAR_SAMPLE_BOOST = 2.5  # multiplier on the existing weight


def _is_current_year_thin(
    prospect_row: pd.Series,
    player_type: str,
    target_year: int | None,
) -> bool:
    """True iff the latest stage is in ``target_year`` and the player's
    in-season sample is below the settled threshold."""
    if target_year is None:
        from diamond_projections.config import DEFAULT_SEASON_END
        target_year = DEFAULT_SEASON_END
    row_year = prospect_row.get("year")
    if row_year is None or pd.isna(row_year):
        return False
    try:
        if int(row_year) != int(target_year):
            return False
    except (TypeError, ValueError):
        return False
    if player_type == "hitter":
        cyp = prospect_row.get("current_year_pa")
        if cyp is None or pd.isna(cyp):
            return False
        return float(cyp) < _CURRENT_YEAR_THIN_PA
    cyi = prospect_row.get("current_year_ip")
    if cyi is None or pd.isna(cyi):
        return False
    return float(cyi) < _CURRENT_YEAR_THIN_IP


def _boost_sample_weight(
    weights: np.ndarray,
    feature_cols: list[str],
    boost: float = _CURRENT_YEAR_SAMPLE_BOOST,
) -> np.ndarray:
    """Return a copy of ``weights`` with sample-size feature weights
    multiplied by ``boost``."""
    out = weights.copy()
    for col_name in ("sample_pa_log", "sample_ip_log"):
        if col_name in feature_cols:
            idx = feature_cols.index(col_name)
            out[idx] = out[idx] * boost
    return out


def _stage_weight_vector(player_type: str, stage: str) -> np.ndarray:
    """Base weight × stage multiplier for each feature."""
    base = _feature_weights(player_type)
    cols = _feature_cols(player_type)
    mults = STAGE_WEIGHT_MULTIPLIERS.get(stage, {})
    return np.array([
        base.get(c, 1.0) * mults.get(c, 1.0)
        for c in cols
    ])


# ---------------------------------------------------------------------------
# Historical pool
# ---------------------------------------------------------------------------
def build_historical_pool(
    features_df: pd.DataFrame,
    min_draft_year: int = 2005,
    max_draft_year: int | None = None,
    min_years_matured: int = 10,
    player_type: str = "hitter",
    reached_level_rank: int | None = None,
) -> pd.DataFrame:
    """Filter `features_df` to rows usable as comps.

    Keeps players whose first pro season was old enough that their career
    outcome is a reasonable snapshot. Players drafted after `max_draft_year`
    are still actively developing and shouldn't be comps. Default requires
    10+ years post-draft so even recent comps have had time for peak
    seasons and career-shape to stabilize; projecting against players
    whose careers are still mid-arc pulls the projected-career-WAR
    estimate toward their current (incomplete) totals.
    """
    if max_draft_year is None:
        max_draft_year = int(features_df["effective_draft_year"].max()) - min_years_matured

    in_window = (
        (features_df["effective_draft_year"] >= min_draft_year)
        & (features_df["effective_draft_year"] <= max_draft_year)
    )

    pool = features_df[
        in_window & features_df["has_outcome"]
    ].copy()

    # Optional experiment: keep only players who eventually reached at
    # least `reached_level_rank` (5 = AAA, 6 = MLB). This trades pool
    # size for comp quality — used to sharpen projections for top
    # prospects by comparing to "candidates who at least made AAA".
    if reached_level_rank is not None and not pool.empty:
        # Max highest_level_rank achieved across any dev stage per player
        max_rank = pool.groupby("player_id")["highest_level_rank"].max()
        qualifying = set(max_rank[max_rank >= reached_level_rank].index)
        pool = pool[pool["player_id"].isin(qualifying)]
        logger.info(
            "reached_level_rank=%d filter: %d rows / %d players kept",
            reached_level_rank, len(pool), pool["player_id"].nunique(),
        )

    pool["tier"] = pool.apply(
        lambda r: tier_from_outcome(
            r["is_mlber"], r["career_war"],
            r.get("peak_season_war", 0.0),
            player_type=player_type,
            position_group=r.get("position_group"),
        ),
        axis=1,
    )
    logger.info(
        "Historical pool: %d rows / %d players (draft %d-%d)",
        len(pool), pool["player_id"].nunique(),
        min_draft_year, max_draft_year,
    )
    logger.info("  Tier distribution: %s", pool["tier"].value_counts().to_dict())
    return pool


# ---------------------------------------------------------------------------
# Comp model
# ---------------------------------------------------------------------------
class CompModel:
    """Serializable container for the comp-based projection model.

    Fits per dev stage: an imputer (median) and StandardScaler, then stores
    the scaled & weighted pool feature matrix for distance queries.
    """

    # Statcast columns that, if BOTH prospect and comp have real values,
    # contribute an additional similarity term. Per-feature standardization
    # happens from the per-stage non-NaN stats.
    STATCAST_BONUS_COLS_HITTER = [
        "sc_avg_ev", "sc_hard_hit_pct", "sc_barrel_pct",
        "sc_xwoba", "sc_sprint_speed",
    ]
    STATCAST_BONUS_COLS_PITCHER = [
        "sc_avg_fb_velo", "sc_avg_fb_spin", "sc_xera", "sc_xwoba_allowed",
    ]
    # Per-player-type Statcast-bonus weight. Applied at find_comps only
    # when BOTH prospect and comp have real Statcast values AND the
    # prospect is MLB-level (MiLB has no Statcast data in our DB, so
    # the bonus is a no-op for MiLB comps). Tuned on the post-Tier-1
    # walk-forward 2016–2019 holdout via grid sweep (2026-04-22):
    #
    #   hitter:  sweep [0.00 ... 1.00] — AUC Star peaks 0.938 @ 0.30,
    #            AUC MLBer plateau 0.884 across 0.25-0.40. Brier and WAR
    #            RMSE improve monotonically with weight up to 0.50.
    #            0.30 picks the AUC-peak region with best calibration.
    #   pitcher: sweep [0.00 ... 1.00] — AUC MLBer monotonically drops
    #            with any weight (validated prior "AUC issues for
    #            pitchers" finding). Off is the AUC-preserving choice.
    _STATCAST_BONUS_WEIGHTS = {
        "hitter":  0.30,
        # Step 5: pitcher Statcast bonus re-tested under Design A
        # walk-forward + volume-floor Star labels. Old comment claimed
        # any non-zero weight hurt AUC under the leaky pre-Tier-1
        # regime; under honest validation this is being re-swept.
        "pitcher": 0.30,
    }

    @property
    def statcast_bonus_weight(self) -> float:
        return self._STATCAST_BONUS_WEIGHTS.get(self.player_type, 0.0)

    def __init__(self, player_type: str, zero_weight_features: frozenset = frozenset()):
        self.player_type = player_type
        self.feature_cols = _feature_cols(player_type)
        self.feature_weights = _feature_weights(player_type)
        # Features kept out of the distance entirely (weight 0 at every
        # stage), e.g. scouting grades for the stats-only prospect model.
        self.zero_weight_features = frozenset(zero_weight_features)
        self.imputer: dict[str, SimpleImputer] = {}
        self.scaler: dict[str, StandardScaler] = {}
        self.pool_scaled: dict[str, np.ndarray] = {}
        self.pool_meta: dict[str, pd.DataFrame] = {}
        # Per-stage weight vectors for adaptive weighting.
        self.weight_vec_by_stage: dict[str, np.ndarray] = {}
        # Which feature columns were ENTIRELY NaN in the fit pool for
        # each stage. Those get a constant neutral-50 default at both
        # fit and inference — other columns let SimpleImputer median-
        # impute. Stored so inference doesn't mis-treat a single-row
        # NaN as "all-NaN" (which inflates z-scores catastrophically).
        self.all_nan_cols_by_stage: dict[str, np.ndarray] = {}
        # Raw Statcast values per pool row + their per-stage means/stds
        # used for standardization. Keyed by stage then column.
        self.statcast_pool: dict[str, pd.DataFrame] = {}
        self.statcast_stats: dict[str, dict[str, tuple[float, float]]] = {}
        # Kept for back-compat / unit tests; live code uses per-stage vec.
        self._weight_vec: np.ndarray = np.array(
            [0.0 if c in self.zero_weight_features else self.feature_weights.get(c, 1.0)
             for c in self.feature_cols]
        )

    @property
    def statcast_bonus_cols(self) -> list[str]:
        return (self.STATCAST_BONUS_COLS_HITTER
                if self.player_type == "hitter"
                else self.STATCAST_BONUS_COLS_PITCHER)

    def fit(self, pool_df: pd.DataFrame) -> None:
        # Guard: if a future refactor ever adds an outcome column to the
        # feature allowlist, fail fast here rather than silently leak the
        # label into the distance metric.
        from diamond_projections.features import OUTCOME_COLUMNS
        leaked = set(self.feature_cols) & OUTCOME_COLUMNS
        if leaked:
            raise ValueError(
                f"Outcome columns present in feature allowlist: {sorted(leaked)}. "
                "Remove them from HITTER_COMP_FEATURES / PITCHER_COMP_FEATURES."
            )
        bonus_cols = self.statcast_bonus_cols
        for stage, group in pool_df.groupby("dev_stage"):
            # Capture Statcast columns per pool row WITHOUT imputing —
            # NaN here will short-circuit the bonus term at inference.
            sc_cols_present = [c for c in bonus_cols if c in group.columns]
            if sc_cols_present:
                self.statcast_pool[stage] = group[
                    sc_cols_present
                ].reset_index(drop=True)
                # Standardization stats per column (from non-NaN values)
                stats = {}
                for c in sc_cols_present:
                    col = group[c].dropna()
                    mu = float(col.mean()) if len(col) else 0.0
                    sd = float(col.std()) if len(col) > 1 else 1.0
                    stats[c] = (mu, sd if sd > 1e-6 else 1.0)
                self.statcast_stats[stage] = stats

            # reindex: a feature column absent from the frame (e.g. a pool
            # built before it existed) is all-NaN and handled like one below.
            X = group.reindex(columns=self.feature_cols).astype(float).values
            # Nullable columns (e.g. scouting grades) may be entirely NaN in
            # historical data. Fill ONLY those columns with a neutral-50
            # default so the column survives into training as a constant.
            # For mixed columns we leave NaN in place and let SimpleImputer
            # median-fill. (Earlier versions filled mixed-column NaN with 0,
            # which silently corrupted the scaler.)
            all_nan = np.all(np.isnan(X), axis=0)
            if all_nan.any():
                nan_mask = np.isnan(X) & all_nan[None, :]
                X = np.where(nan_mask, 50.0, X)
            self.all_nan_cols_by_stage[stage] = all_nan.copy()
            imputer = SimpleImputer(strategy="median")
            X_imp = imputer.fit_transform(X)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_imp)
            # Zero-variance columns (e.g. a scouting column all-filled to 50)
            # produce NaN after StandardScaler; replace with 0.
            X_scaled = np.nan_to_num(X_scaled, nan=0.0)
            # Per-stage adaptive weight vector
            stage_weights = _stage_weight_vector(self.player_type, stage)
            zero = getattr(self, "zero_weight_features", frozenset())
            if zero:
                stage_weights = np.where([c in zero for c in self.feature_cols], 0.0, stage_weights)
            self.weight_vec_by_stage[stage] = stage_weights
            X_weighted = X_scaled * stage_weights
            self.imputer[stage] = imputer
            self.scaler[stage] = scaler
            self.pool_scaled[stage] = X_weighted
            meta = group[[
                "player_id", "dev_stage", "year",
                "is_mlber", "is_star", "career_war",
                "peak_season_war", "highest_level",
                "highest_level_rank",
            ]].reset_index(drop=True)
            meta["tier"] = group["tier"].values
            self.pool_meta[stage] = meta

    def _transform_one(self, prospect_row: pd.Series, stage: str) -> np.ndarray | None:
        if stage not in self.imputer:
            return None
        X = np.array([[
            prospect_row.get(c, np.nan) for c in self.feature_cols
        ]], dtype=float)
        # Apply the same neutral-50 fill used at fit — but ONLY to columns
        # that were genuinely all-NaN in the training pool. Using
        # `np.all(np.isnan(X), axis=0)` on a 1-row input would incorrectly
        # flag any NaN-in-this-row column as "all-NaN" and fill 50, which
        # z-scores to extreme values against the fitted scaler.
        all_nan = self.all_nan_cols_by_stage.get(stage)
        if all_nan is not None and all_nan.any():
            nan_mask = np.isnan(X) & all_nan[None, :]
            X = np.where(nan_mask, 50.0, X)
        X = self.imputer[stage].transform(X)
        X = self.scaler[stage].transform(X)
        X = np.nan_to_num(X, nan=0.0)
        # Use per-stage adaptive weights (falls back to base if stage
        # wasn't fit — e.g. an unseen dev_stage).
        weights = self.weight_vec_by_stage.get(stage, self._weight_vec)
        # Current-year-thin override: bump sample-size feature weights
        # when the prospect's latest stage is in the current target
        # year and the in-season sample is below the settled threshold.
        # Historical holdout rows (year < target_year) never trigger,
        # so honest walk-forward AUC is unchanged.
        if _is_current_year_thin(prospect_row, self.player_type, None):
            weights = _boost_sample_weight(weights, self.feature_cols)
        return X * weights

    def explain_similarity(
        self,
        prospect_row: pd.Series,
        comp_player_id: int,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Return the top-K features that most contributed to the
        (scaled+weighted) distance between the prospect and the comp.

        Contributions are reported as positive magnitudes — bigger value
        = feature pulled the two apart more. Useful for answering
        "what makes them similar / different?"
        """
        stage = prospect_row.get("dev_stage")
        if stage not in self.pool_scaled:
            return []
        meta = self.pool_meta[stage]
        row_mask = (meta["player_id"] == int(comp_player_id)).values
        if not row_mask.any():
            return []
        p_vec = self._transform_one(prospect_row, stage)
        if p_vec is None:
            return []
        c_vec = self.pool_scaled[stage][row_mask][0]
        diffs = np.abs(p_vec[0] - c_vec)
        ranked = sorted(
            zip(self.feature_cols, diffs),
            key=lambda x: -float(x[1]),
        )
        return [(name, float(d)) for name, d in ranked[:top_k]]

    def find_comps(
        self,
        prospect_row: pd.Series,
        n_comps: int = 30,
    ) -> pd.DataFrame:
        stage = prospect_row.get("dev_stage")
        X = self._transform_one(prospect_row, stage)
        if X is None or stage not in self.pool_scaled:
            logger.debug("No historical pool for dev_stage %r", stage)
            return pd.DataFrame()

        pool_X = self.pool_scaled[stage]
        pool_meta = self.pool_meta[stage]
        distances = np.sqrt(((pool_X - X) ** 2).sum(axis=1))

        # ---- Asymmetric sample-size penalty ----
        # The symmetric L2 above penalizes a comp equally whether it has
        # MORE or LESS data than the prospect. But a low-volume comp's
        # career-outcome label is noisier (smaller sample for the rate
        # stats that drove its eventual tier). So we add a one-sided
        # supplement: when the comp's sample is BELOW the prospect's,
        # multiply that column's contribution by ``_ASYMM_SAMPLE_FACTOR``.
        # When the comp has more data, no change.
        for col, factor, direction in _ASYMM_PENALTIES_BY_TYPE.get(
            self.player_type, []
        ):
            if col not in self.feature_cols or factor <= 1.0:
                continue
            s_idx = self.feature_cols.index(col)
            if direction == "below":
                deficit = X[0, s_idx] - pool_X[:, s_idx]
            else:  # "above"
                deficit = pool_X[:, s_idx] - X[0, s_idx]
            extra = np.where(
                deficit > 0,
                (factor - 1.0) * deficit ** 2,
                0.0,
            )
            distances = np.sqrt(distances ** 2 + extra)

        # ---- Statcast-aware bonus ----
        # When the PROSPECT is at MLB level AND a given pool comp is
        # ALSO at MLB level AND both have real Statcast values, we add a
        # standardized-distance term that sharpens the match. All other
        # cases (MiLB prospects, MiLB comps, any missing Statcast) get
        # zero bonus so we don't distort distances where Statcast
        # isn't signal.
        prospect_level = prospect_row.get("highest_level_rank")
        sc_pool = self.statcast_pool.get(stage)
        sc_stats = self.statcast_stats.get(stage, {})
        if (sc_pool is not None and sc_stats
                and prospect_level is not None
                and not pd.isna(prospect_level)
                and int(prospect_level) >= 6):   # MLB
            prospect_sc = {c: prospect_row.get(c) for c in sc_stats}
            prospect_has_any = any(
                v is not None and not pd.isna(v)
                for v in prospect_sc.values()
            )
            if prospect_has_any:
                bonus = np.zeros(len(pool_X))
                # Only pool comps that also reached MLB
                pool_is_mlb = (
                    pool_meta["highest_level"].values == "MLB"
                    if "highest_level" in pool_meta.columns
                    else np.ones(len(pool_X), dtype=bool)
                )
                for col, (mu, sd) in sc_stats.items():
                    p_val = prospect_sc.get(col)
                    if p_val is None or pd.isna(p_val):
                        continue
                    comp_col = sc_pool[col].values
                    p_z = (float(p_val) - mu) / sd
                    c_z = (comp_col - mu) / sd
                    has_val = ~np.isnan(comp_col)
                    mask = has_val & pool_is_mlb
                    bonus[mask] += (p_z - c_z[mask]) ** 2
                distances = distances + self.statcast_bonus_weight * np.sqrt(bonus)

        # Drop self-comps: players in the pool who have already had their
        # career labeled may otherwise match themselves at distance 0.
        pid = prospect_row.get("player_id")
        if pid is not None and "player_id" in pool_meta.columns:
            mask = pool_meta["player_id"].values != int(pid)
            if not mask.all():
                distances = distances.copy()
                distances[~mask] = np.inf

        # Snapshot the broad-pool distance distribution BEFORE the
        # level-match filter clips most rows to inf. Used below for the
        # display-only ``similarity_pool_pct`` so the percentile scale
        # reflects the whole stage's distance spread, not the tight
        # level-matched subset that survives.
        broad_distances = distances[np.isfinite(distances)]

        # ---- Level-matched filter ----
        # Only compare to pool comps whose highest_level_rank at this
        # dev stage is within ±1 of the prospect's. A Draft+3 MLB
        # prospect should only match to Draft+3 pool players who
        # reached AAA or MLB, not to ones who topped out at A+. This
        # dramatically tightens "apples to apples" similarity.
        prospect_level = prospect_row.get("highest_level_rank")
        if (prospect_level is not None
                and not pd.isna(prospect_level)
                and "highest_level_rank" in pool_meta.columns):
            lvl = int(prospect_level)
            pool_lvls = pool_meta["highest_level_rank"].values
            off = np.abs(pool_lvls - lvl)
            # Allow ±1 rank. If that yields <10 candidates, relax to ±2.
            mask_lvl = off <= 1
            if mask_lvl.sum() < 10:
                mask_lvl = off <= 2
            if mask_lvl.sum() >= 5:
                distances = distances.copy()
                distances[~mask_lvl] = np.inf

        top_idx = np.argsort(distances)[:n_comps]
        # Guard against the case where fewer than n_comps non-self rows exist
        valid = distances[top_idx] != np.inf
        top_idx = top_idx[valid]
        meta = pool_meta.iloc[top_idx].copy()
        meta["distance"] = distances[top_idx]

        # Similarity via exponential decay on distance. Scale set to the
        # 75th-percentile of finite distances — using the median made
        # "close" comps score ~0.5 even when they were a legit tight
        # match (distance ~ median meant exp(-1) ≈ 0.37). With the 75th
        # percentile as scale, a comp at median-distance now scores
        # ~0.75 instead; bucketing thresholds were also recalibrated
        # below to match the new distribution.
        finite = distances[np.isfinite(distances)]
        if len(finite):
            scale = float(np.percentile(finite, 75))
        else:
            scale = 1.0
        if scale <= 0:
            scale = 1.0
        meta["similarity"] = np.exp(-meta["distance"] / scale)

        # Pool-relative similarity, used for *display only* (the comp
        # table + similarity charts on the rankings page). The exp-decay
        # similarity above hugs the top of [0, 1] for top-30 comps because
        # they are by construction the closest — visually compressed.
        # ``similarity_pool_pct`` rescales each comp's distance against
        # the BROAD pool's spread captured before the level-match filter,
        # so the score reads like a percentile against the whole stage:
        # top comp ≈ 99%, top-30 ≈ 80-90%, pool median ≈ 50%.
        if len(broad_distances):
            d_min = float(broad_distances.min())
            d_p95 = float(np.percentile(broad_distances, 95))
        else:
            d_min, d_p95 = 0.0, 1.0
        span = max(d_p95 - d_min, 1e-9)
        meta["similarity_pool_pct"] = np.clip(
            1.0 - (meta["distance"] - d_min) / span, 0.0, 1.0
        )
        return meta.reset_index(drop=True)

    def project(
        self,
        prospect_row: pd.Series,
        n_comps: int = 30,
        similarity_power: float = 2.0,
        age_adjust: bool = True,
    ) -> dict:
        comps = self.find_comps(prospect_row, n_comps=n_comps)
        if comps.empty:
            return {
                "tier_probs": {t: float("nan") for t in TIERS},
                "p_mlber": float("nan"),
                "p_star": float("nan"),
                "projected_career_war": float("nan"),
                "projected_peak_war": float("nan"),
                "role_tier": "Unknown",
                "comps": comps,
                "n_comps_used": 0,
            }

        weights = comps["similarity"].values ** similarity_power
        total_w = weights.sum()
        if total_w <= 0:
            weights = np.ones_like(weights) / len(weights)
            total_w = weights.sum()
        else:
            weights = weights / total_w

        tier_probs = {t: 0.0 for t in TIERS}
        for t in TIERS:
            mask = (comps["tier"] == t).values
            tier_probs[t] = float(weights[mask].sum())

        p_mlber = 1.0 - tier_probs["Bust"]
        p_star = tier_probs["All-Star"] + tier_probs["Elite"]

        career_war = float(np.average(comps["career_war"].values, weights=weights))
        peak_vals = comps["peak_season_war"].fillna(0.0).values
        peak_war = float(np.average(peak_vals, weights=weights))

        role_tier = max(tier_probs, key=tier_probs.get)

        # Monte Carlo percentile bands. Sample the comp distribution
        # weighted by similarity^similarity_power; each draw yields a
        # (career_war, peak_war) pair. The resulting P25/P50/P75 bracket
        # the range of plausible outcomes — narrow when comps agree,
        # wide when they disagree.
        rng = np.random.default_rng(0xBA5EBA11)
        n_samples = 5000
        idx = rng.choice(
            len(comps), size=n_samples, replace=True, p=weights,
        )
        sampled_career = comps["career_war"].values[idx]
        sampled_peak = comps["peak_season_war"].fillna(0.0).values[idx]
        career_bands = {
            "p10": float(np.percentile(sampled_career, 10)),
            "p25": float(np.percentile(sampled_career, 25)),
            "p50": float(np.percentile(sampled_career, 50)),
            "p75": float(np.percentile(sampled_career, 75)),
            "p90": float(np.percentile(sampled_career, 90)),
        }
        peak_bands = {
            "p10": float(np.percentile(sampled_peak, 10)),
            "p25": float(np.percentile(sampled_peak, 25)),
            "p50": float(np.percentile(sampled_peak, 50)),
            "p75": float(np.percentile(sampled_peak, 75)),
            "p90": float(np.percentile(sampled_peak, 90)),
        }
        # Subsample to 500 points for downstream density plotting.
        sub = rng.choice(n_samples, size=min(500, n_samples), replace=False)
        career_samples = sampled_career[sub].tolist()
        peak_samples = sampled_peak[sub].tolist()

        # Tier-conditional WAR: weighted mean of career / peak WAR *given*
        # the prospect reaches at least tier T. This lets the card show
        # a WAR figure that matches the advertised headline tier —
        # averaging over the "if he makes it as advertised" scenario
        # instead of over all comps (including Bust) or just non-Bust.
        #
        # Example — Schlittler's headline is Probable Elite (16% P(Elite)):
        #   floor=Platoon: mean ≈ 13 WAR  (old conditional_career_war)
        #   floor=Starter: mean ≈ 18 WAR
        #   floor=All-Star: mean ≈ 26 WAR
        #   floor=Elite:    mean ≈ 42 WAR
        # The display picks the floor that matches the headline tier.
        peaks_full = comps["peak_season_war"].fillna(0.0).values
        careers_full = comps["career_war"].values
        tier_ranks = np.array([TIER_RANK.get(t, 0) for t in comps["tier"].values])

        # Raw per-floor means (before shrinkage).
        raw_tier_cond: dict[str, dict[str, float]] = {}
        raw_tier_eff_n: dict[str, float] = {}
        for floor_tier in TIERS:
            floor_rank = TIER_RANK[floor_tier]
            mask = tier_ranks >= floor_rank
            if mask.any() and weights[mask].sum() > 0:
                w = weights[mask] / weights[mask].sum()
                raw_tier_cond[floor_tier] = {
                    "career": float(np.average(careers_full[mask], weights=w)),
                    "peak": float(np.average(peaks_full[mask], weights=w)),
                }
                # Effective count: sum(w)^2 / sum(w^2) — Kish's effective
                # sample size. A single dominant comp gives ~1; evenly
                # weighted N comps give ~N.
                weights_unnorm = weights[mask]
                raw_tier_eff_n[floor_tier] = float(
                    (weights_unnorm.sum() ** 2)
                    / (weights_unnorm ** 2).sum()
                )
            # else: omit — shrinkage step below will fall through.

        # Empirical-Bayes shrinkage: when the effective comp count for
        # a tier floor is small, blend toward the next-tier-down mean.
        # Shrinkage weight = prior_n / (prior_n + eff_n). With prior_n=3,
        # a floor with 2 effective comps gets 60% shrunk toward the
        # broader base rate; a floor with 10 comps only gets 23% shrunk.
        # This tames the Sirota case (55 WAR off 2 Elite comps).
        PRIOR_N = 3.0
        shrink_order = ["Platoon-Bench", "Starter", "All-Star", "Elite"]
        tier_conditional_war: dict[str, dict[str, float]] = {}
        prev = None
        for floor_tier in shrink_order:
            raw = raw_tier_cond.get(floor_tier)
            if raw is None:
                # Inherit parent mean if this floor has 0 comps
                if prev is not None:
                    tier_conditional_war[floor_tier] = dict(prev)
                continue
            if prev is None:
                tier_conditional_war[floor_tier] = raw
            else:
                eff_n = raw_tier_eff_n.get(floor_tier, 0.0)
                w_raw = eff_n / (eff_n + PRIOR_N)
                w_prior = 1.0 - w_raw
                tier_conditional_war[floor_tier] = {
                    "career": w_raw * raw["career"] + w_prior * prev["career"],
                    "peak":   w_raw * raw["peak"]   + w_prior * prev["peak"],
                }
            prev = tier_conditional_war[floor_tier]

        # ---- Age adjustment ----
        # Comps' career WAR is their FULL career. For a prospect who's
        # already played N pro years (especially MLBers like Pages or
        # Rushing), part of that career is in the past. We project
        # REMAINING career WAR by scaling each tier-conditional mean
        # down by the fraction of the average career the prospect has
        # already consumed, given their age.
        if age_adjust:
            age = prospect_row.get("age")
            if age is not None and not pd.isna(age):
                # Typical career shape: debut at ~23, peak ~27, decline
                # through ~36. Fraction of career WAR consumed by age:
                #   <=20: 0.0  | 23: ~0.10 | 25: ~0.25 | 27: ~0.45
                #   30: ~0.65 | 33: ~0.85 | 36+: ~0.95
                def _consumed(a: float) -> float:
                    # Piece-wise linear approximation of the above curve
                    if a <= 20:    return 0.00
                    if a <= 23:    return 0.03 * (a - 20)         # 0→0.09
                    if a <= 25:    return 0.09 + 0.08 * (a - 23)  # →0.25
                    if a <= 27:    return 0.25 + 0.10 * (a - 25)  # →0.45
                    if a <= 30:    return 0.45 + 0.067 * (a - 27) # →0.65
                    if a <= 33:    return 0.65 + 0.067 * (a - 30) # →0.85
                    if a <= 36:    return 0.85 + 0.033 * (a - 33) # →0.95
                    return 0.95

                consumed = _consumed(float(age))
                remaining = max(0.02, 1.0 - consumed)

                # Scale the POINT estimate and all tier-conditional means
                # by `remaining`. Peak WAR is NOT scaled — a peak season
                # could still be ahead regardless of age (for now — a
                # future refinement would model peak-age vs current-age).
                career_war = career_war * remaining
                cond_career_scaled = {
                    t: {
                        "career": v["career"] * remaining,
                        "peak":   v["peak"],
                    }
                    for t, v in tier_conditional_war.items()
                }
                tier_conditional_war = cond_career_scaled

                # Also scale the MC bands so P25/P75 ranges stay coherent
                career_bands = {
                    k: v * remaining for k, v in career_bands.items()
                }

        # Back-compat alias: conditional_{career,peak}_war == Platoon-floor
        cond_career = tier_conditional_war.get(
            "Platoon-Bench", {}).get("career", career_war)
        cond_peak = tier_conditional_war.get(
            "Platoon-Bench", {}).get("peak", peak_war)

        return {
            "tier_probs": tier_probs,
            "p_mlber": p_mlber,
            "p_star": p_star,
            "projected_career_war": career_war,
            "projected_peak_war": peak_war,
            "conditional_career_war": cond_career,
            "conditional_peak_war": cond_peak,
            "tier_conditional_war": tier_conditional_war,
            "career_war_bands": career_bands,
            "peak_war_bands": peak_bands,
            "career_war_samples": career_samples,
            "peak_war_samples": peak_samples,
            "role_tier": role_tier,
            "comps": comps,
            "n_comps_used": len(comps),
        }


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------
def save_comp_model(model: CompModel, player_type: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{player_type}_comp_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Saved comp model to %s", path)
    return path


def load_comp_model(player_type: str) -> CompModel | None:
    path = MODEL_DIR / f"{player_type}_comp_model.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------
def predict_prospects(
    model: CompModel,
    prospects_df: pd.DataFrame,
    n_comps: int = 30,
    similarity_power: float = 2.0,
) -> pd.DataFrame:
    """Project each row in `prospects_df`."""
    rows = []
    for _, row in prospects_df.iterrows():
        proj = model.project(row, n_comps=n_comps,
                             similarity_power=similarity_power)
        probs = proj["tier_probs"]
        out = {
            "player_id": int(row["player_id"]),
            "dev_stage": row["dev_stage"],
            "year": row.get("year"),
            "p_elite": probs["Elite"],
            "p_allstar": probs["All-Star"],
            "p_starter": probs["Starter"],
            "p_platoon": probs["Platoon-Bench"],
            "p_bust": probs["Bust"],
            "p_mlber": proj["p_mlber"],
            "p_star": proj["p_star"],
            "projected_career_war": proj["projected_career_war"],
            "projected_peak_war": proj["projected_peak_war"],
            "role_tier": proj["role_tier"],
            "n_comps_used": proj["n_comps_used"],
        }
        for k in ("milbe_woba", "milbe_fip", "k_pct", "bb_pct",
                  "age_vs_level", "highest_level",
                  "primary_league", "total_pa", "total_ip",
                  "effective_draft_year", "years_since_draft"):
            if k in row.index:
                out[k] = row[k]
        rows.append(out)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Odds history and headline
# ---------------------------------------------------------------------------
def build_odds_history(
    model: CompModel,
    features_df: pd.DataFrame,
    player_id: int,
    n_comps: int = 30,
    similarity_power: float = 2.0,
) -> list[dict]:
    """Return one tier-probability row per dev stage the player has reached."""
    rows = features_df[features_df["player_id"] == player_id].copy()
    if rows.empty:
        return []
    rows = rows.sort_values("dev_stage_rank")
    out = []
    for _, row in rows.iterrows():
        proj = model.project(row, n_comps=n_comps,
                             similarity_power=similarity_power)
        probs = proj["tier_probs"]
        out.append({
            "dev_stage": row["dev_stage"],
            "dev_stage_rank": int(row["dev_stage_rank"]),
            "year": int(row["year"]),
            "highest_level": row["highest_level"],
            "p_elite": probs["Elite"],
            "p_allstar": probs["All-Star"],
            "p_starter": probs["Starter"],
            "p_platoon": probs["Platoon-Bench"],
            "p_bust": probs["Bust"],
        })
    return out


_HIGH_BUST_THRESHOLD = 0.65


def headline(tier_probs: dict[str, float]) -> tuple[str, str]:
    """Short WTS-style projection sentence from tier probabilities.

    Uses **cumulative** probabilities — scouts think in terms of "at least
    Starter upside", not "modal outcome is Platoon". So we check tiers from
    highest to lowest and headline the best tier whose cumulative prob
    crosses that tier's threshold. A pitcher with 3% Elite / 9% All-Star /
    18% Starter / 20% Platoon / 50% Bust has P(Starter+)=30%, which reads
    as "Probable Starter" — not "Potential Platoon-Bench".

    Returns (headline_text, headline_tier) so callers can color the headline
    by the tier it advertises, not the modal tier.

    **Bust gating** (CLAUDE.md Tier 6C #14). When ``P(Bust) >=
    0.65`` we tighten how the upside tier is advertised:

      * "Possible {tier}" claims drop entirely — a 5% Elite chance
        is a footnote on a Bust prediction, not a meaningful upside
        signal. We fall through to "Potential MLBer".
      * "Probable {tier}" claims keep the tier label but pick up a
        " · risky" suffix so the contradiction is surfaced rather
        than hidden.
      * "Likely {tier}" can't co-occur with Bust >= 0.65 in practice
        (the cumulative thresholds and Bust together exceed 1.0).
    """
    p_elite = tier_probs.get("Elite", 0.0)
    p_allstar_plus = p_elite + tier_probs.get("All-Star", 0.0)
    p_starter_plus = p_allstar_plus + tier_probs.get("Starter", 0.0)
    p_mlber = p_starter_plus + tier_probs.get("Platoon-Bench", 0.0)
    p_bust = tier_probs.get("Bust", 0.0)
    high_bust = p_bust >= _HIGH_BUST_THRESHOLD

    if p_mlber < 0.20:
        return "Unlikely MLBer", "Bust"

    tier_checks = [
        ("Elite",         p_elite,         {"Likely": 0.18, "Probable": 0.10, "Possible": 0.05}),
        ("All-Star",      p_allstar_plus,  {"Likely": 0.30, "Probable": 0.18, "Possible": 0.10}),
        ("Starter",       p_starter_plus,  {"Likely": 0.45, "Probable": 0.25, "Possible": 0.15}),
        ("Platoon-Bench", p_mlber,         {"Likely": 0.60, "Probable": 0.40, "Possible": 0.25}),
    ]
    risky = " · risky" if high_bust else ""
    for tier_name, cum_p, thr in tier_checks:
        if cum_p >= thr["Likely"]:
            return f"Likely {tier_name}", tier_name
        if cum_p >= thr["Probable"]:
            return f"Probable {tier_name}{risky}", tier_name
        if cum_p >= thr["Possible"] and not high_bust:
            return f"Possible {tier_name}", tier_name

    return "Potential MLBer", "Platoon-Bench"
