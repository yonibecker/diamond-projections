"""MiLBe (Minor League Baseball Equivalency) Engine.

Translates player stats across levels to an MLB-equivalent scale using the
network approach: find players who played at multiple levels, measure the
performance change, and chain conversion factors through the level hierarchy.

Methodology:
  1. Find players with seasons at adjacent levels (same year preferred).
  2. Compute the ratio of performance at the higher vs lower level.
  3. Use weighted median of ratios as the direct conversion factor.
  4. Chain factors: Rookie -> A -> A+ -> AA -> AAA -> MLB.
  5. MiLBe stat = raw stat * chained factor to MLB.

Key design choices to avoid bias:
  - Only use ADJACENT level pairs (no skip-level transitions).
  - Prefer same-year transitions (mid-season promotions) to minimize
    age/development confounds.
  - Include both promotions AND demotions for balance.
  - Use PA/IP-weighted median (not mean) to reduce outlier impact.
  - IQR-based outlier detection with absolute safety bounds.
  - Separate same-year vs consecutive-year transitions with blending.
  - Adaptive blending weights based on transition sample size.
  - Bootstrap confidence intervals on all factors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import select

from diamond_projections.db import Session
from diamond_projections.metrics import (
    BattingLine,
    PitchingLine,
    calc_fip,
    calc_k_minus_bb_pct,
    calc_woba,
)
from diamond_projections.models import (
    BattingStats,
    InternationalBattingStats,
    InternationalPitchingStats,
    InternationalSeason,
    PitchingStats,
    Player,
    Season,
)

logger = logging.getLogger(__name__)

# Ordered from lowest to highest difficulty.
# "College" sits below Rookie as a pre-professional level — roughly A-equivalent
# per CLAUDE.md spec but placed before Rookie in the chain.
LEVEL_ORDER = ["College", "Rookie", "A", "A+", "AA", "AAA", "MLB"]
LEVEL_RANK = {level: i for i, level in enumerate(LEVEL_ORDER)}

# Adjacent level pairs (the edges in our network).
# College->Rookie is the weakest link (few direct transitions) so we fall back
# to league-average estimation for that edge.
ADJACENT_PAIRS = [
    ("College", "Rookie"),
    ("Rookie", "A"),
    ("A", "A+"),
    ("A+", "AA"),
    ("AA", "AAA"),
    ("AAA", "MLB"),
]

# Minimum thresholds — each stint must clear these to contribute to the
# WLS fit. 25 IP (≈5-6 relief appearances or 3-4 starts) is the lowest
# sample where FIP has enough signal to be useful; below that the HR
# denominator is too small. 50 PA is the equivalent floor for wOBA.
MIN_PA_BATTING = 50
MIN_IP_PITCHING = 25.0
MIN_TRANSITION_PAIRS = 25

# Absolute safety-net bounds for ratios (after IQR filtering)
ABSOLUTE_RATIO_LOWER = 0.1
ABSOLUTE_RATIO_UPPER = 10.0

# Blending weights for same-year vs consecutive-year transitions
SAME_YEAR_BLEND_WEIGHT = 0.6
CONSEC_YEAR_BLEND_WEIGHT = 0.4

# Survivorship / selection correction: low-level edges (Rookie→A, A→A+)
# have ~10-30x more promotions than demotions in our data, so the
# symmetric WLS fit is effectively promotion-only. Promoted cohorts are
# upper-tail at the lower level (they earned promotion), which inflates
# lower-level metrics and shrinks the implied level ratio. Demotions
# carry the opposite bias. Upweighting the minority direction per edge
# pulls the fit toward a bidirectional estimate. The cap prevents a
# handful of demotions at sparse edges from dominating the solve.
DIRECTION_BALANCE_CAP = 5.0

# Age-covariate for transitions. A 28-year-old moving between A and A+
# is typically a post-injury rehab or an org-depth veteran — not
# representative of the "prospect moving between A and A+" level-
# translation signal. Down-weight transitions by how far either player's
# age is from the typical age at their level. Gaussian decay keeps the
# penalty smooth; SIGMA=4 gives weight=0.78 at 2-yr deviation, 0.37 at
# 4-yr deviation, 0.08 at 6-yr deviation.
AGE_WEIGHT_SIGMA = 4.0
# Typical ages per level, used when age-by-level isn't passed explicitly.
# Kept as a module-level fallback so this helper can be called on raw
# agg frames during diagnostics.
_TYPICAL_AGE_AT_LEVEL = {
    "College": 21.5, "Rookie": 19.5, "A": 21.9, "A+": 23.1,
    "AA": 24.7, "AAA": 27.9, "MLB": 29.2,
}

# Bootstrap settings for confidence intervals
N_BOOTSTRAP = 1000
BOOTSTRAP_CI_LEVEL = 0.95


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class MiLBeResult:
    """Result for a single level's MiLBe conversion factor with confidence info."""

    factor: float
    n_transitions: int
    confidence_low: float
    confidence_high: float

    def to_dict(self) -> dict:
        return {
            "factor": self.factor,
            "n_transitions": self.n_transitions,
            "confidence_low": self.confidence_low,
            "confidence_high": self.confidence_high,
        }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_batting_seasons(session=None) -> pd.DataFrame:
    own_session = session is None
    if own_session:
        session = Session()

    try:
        rows = session.execute(
            select(
                Season.player_id, Season.year, Season.level, Season.age,
                BattingStats.pa, BattingStats.ab, BattingStats.hits,
                BattingStats.doubles, BattingStats.triples, BattingStats.home_runs,
                BattingStats.walks, BattingStats.strikeouts, BattingStats.hbp,
            )
            .join(Season.batting)
            .join(Season.player)
            .where(BattingStats.pa >= MIN_PA_BATTING)
            .where(Season.level.in_(LEVEL_ORDER))
        ).all()
    finally:
        if own_session:
            session.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "level", "age",
        "pa", "ab", "hits", "doubles", "triples", "home_runs",
        "walks", "strikeouts", "hbp",
    ])

    def row_woba(r):
        bl = BattingLine(
            pa=int(r.pa), ab=int(r.ab), hits=int(r.hits),
            doubles=int(r.doubles), triples=int(r.triples),
            home_runs=int(r.home_runs), walks=int(r.walks),
            strikeouts=int(r.strikeouts), hbp=int(r.hbp or 0),
        )
        return calc_woba(bl)

    df["woba"] = df.apply(row_woba, axis=1)
    df["level_rank"] = df["level"].map(LEVEL_RANK)
    return df


def load_pitching_seasons(session=None) -> pd.DataFrame:
    own_session = session is None
    if own_session:
        session = Session()

    try:
        rows = session.execute(
            select(
                Season.player_id, Season.year, Season.level, Season.age,
                PitchingStats.ip, PitchingStats.hits_allowed,
                PitchingStats.earned_runs, PitchingStats.walks,
                PitchingStats.strikeouts, PitchingStats.home_runs_allowed,
            )
            .join(Season.pitching)
            .join(Season.player)
            .where(PitchingStats.ip >= MIN_IP_PITCHING)
            .where(Season.level.in_(LEVEL_ORDER))
        ).all()
    finally:
        if own_session:
            session.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "level", "age",
        "ip", "hits_allowed", "earned_runs", "walks", "strikeouts",
        "home_runs_allowed",
    ])

    def row_fip(r):
        pl = PitchingLine(
            ip=float(r.ip), hits_allowed=int(r.hits_allowed),
            earned_runs=int(r.earned_runs), walks=int(r.walks),
            strikeouts=int(r.strikeouts), home_runs_allowed=int(r.home_runs_allowed),
        )
        return calc_fip(pl)

    df["fip"] = df.apply(row_fip, axis=1)
    df["level_rank"] = df["level"].map(LEVEL_RANK)
    return df


# ---------------------------------------------------------------------------
# Transition detection — adjacent levels only
# ---------------------------------------------------------------------------


def _find_transitions(
    df: pd.DataFrame,
    metric_col: str,
    volume_col: str,
) -> pd.DataFrame:
    """Find players who played at adjacent levels in the same or consecutive years.

    For each player, finds pairs (lower_level_season, higher_level_season) where:
      - The levels are adjacent in the hierarchy
      - Same year (preferred) or consecutive years
      - Both seasons have valid metric values

    Returns DataFrame with: player_id, lower_level, higher_level, year_gap,
      lower_metric, higher_metric, lower_volume, higher_volume
    """
    adjacent_set = {(a, b) for a, b in ADJACENT_PAIRS}
    transitions = []

    for player_id, group in df.groupby("player_id"):
        group = group.sort_values(["year", "level_rank"])
        rows = group.to_dict("records")

        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                r1, r2 = rows[i], rows[j]
                year_gap = r2["year"] - r1["year"]
                if year_gap > 1:
                    break  # too far apart, stop looking

                pair = (r1["level"], r2["level"])
                if pair not in adjacent_set:
                    continue

                v1 = r1.get(metric_col)
                v2 = r2.get(metric_col)
                if v1 is None or v2 is None or v1 <= 0 or v2 <= 0:
                    continue

                transitions.append({
                    "player_id": player_id,
                    "lower_level": r1["level"],
                    "higher_level": r2["level"],
                    "year_gap": year_gap,
                    "lower_metric": v1,
                    "higher_metric": v2,
                    "lower_volume": r1[volume_col],
                    "higher_volume": r2[volume_col],
                })

    if not transitions:
        return pd.DataFrame()
    return pd.DataFrame(transitions)


def find_batting_transitions(df: pd.DataFrame) -> pd.DataFrame:
    return _find_transitions(df, "woba", "pa")


def find_pitching_transitions(df: pd.DataFrame) -> pd.DataFrame:
    return _find_transitions(df, "fip", "ip")


# ---------------------------------------------------------------------------
# Outlier detection and filtering
# ---------------------------------------------------------------------------


def _filter_outliers_iqr(ratios: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Filter outliers using IQR method with absolute safety-net bounds.

    Uses 1.5 * IQR fences, but also enforces absolute bounds of
    ABSOLUTE_RATIO_LOWER and ABSOLUTE_RATIO_UPPER as a safety net.

    Returns filtered (ratios, weights) arrays.
    """
    q1, q3 = np.percentile(ratios, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Apply absolute safety-net bounds
    lower_bound = max(lower_bound, ABSOLUTE_RATIO_LOWER)
    upper_bound = min(upper_bound, ABSOLUTE_RATIO_UPPER)

    mask = (ratios >= lower_bound) & (ratios <= upper_bound)
    return ratios[mask], weights[mask]


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------


def _bootstrap_ci(
    ratios: np.ndarray,
    weights: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
) -> tuple[float, float]:
    """Compute bootstrap confidence interval for the weighted median.

    Returns (ci_low, ci_high).
    """
    if len(ratios) < 3:
        return (float(np.min(ratios)), float(np.max(ratios)))

    rng = np.random.default_rng(seed=42)
    medians = np.empty(n_bootstrap)
    n = len(ratios)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        medians[b] = _weighted_median(ratios[idx], weights[idx])

    alpha = (1.0 - ci_level) / 2.0
    ci_low = float(np.percentile(medians, 100 * alpha))
    ci_high = float(np.percentile(medians, 100 * (1.0 - alpha)))
    return ci_low, ci_high


# ---------------------------------------------------------------------------
# Compute conversion factors
# ---------------------------------------------------------------------------


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median."""
    sorted_idx = np.argsort(values)
    sorted_vals = values[sorted_idx]
    sorted_weights = weights[sorted_idx]
    cumw = np.cumsum(sorted_weights)
    cutoff = sorted_weights.sum() / 2.0
    return float(sorted_vals[cumw >= cutoff][0])


def _compute_ratio_for_group(
    g: pd.DataFrame,
) -> tuple[float, int, float, float] | None:
    """Compute weighted median ratio for a group of transitions.

    Returns (factor, n_pairs, ci_low, ci_high) or None if insufficient data.
    """
    ratios = (g["higher_metric"] / g["lower_metric"]).values
    weights = np.minimum(g["lower_volume"].values, g["higher_volume"].values).astype(float)

    # IQR-based outlier filtering with absolute safety bounds
    ratios, weights = _filter_outliers_iqr(ratios, weights)

    if len(ratios) < MIN_TRANSITION_PAIRS:
        return None

    factor = _weighted_median(ratios, weights)
    ci_low, ci_high = _bootstrap_ci(ratios, weights)
    return factor, len(ratios), ci_low, ci_high


def compute_adjacent_factors(
    transitions: pd.DataFrame,
    metric_type: str = "batting",
) -> dict[tuple[str, str], dict]:
    """Compute the conversion factor for each adjacent level pair.

    For batting (wOBA): factor = weighted_median(higher_woba / lower_woba).
      factor < 1 means performance drops at the harder level (expected).

    For pitching (FIP): factor = weighted_median(higher_fip / lower_fip).
      factor > 1 means FIP gets worse at the harder level (expected for FIP,
      since higher FIP = worse).

    Same-year and consecutive-year transitions are computed separately and then
    blended (60/40 weighting favoring same-year when both have sufficient data).

    Returns dict of (lower_level, higher_level) -> {factor, n_pairs, n_same_year,
      median_ratio, mean_ratio, confidence_low, confidence_high}.
    """
    factors = {}

    for (lower, higher), group in transitions.groupby(["lower_level", "higher_level"]):
        same_year = group[group["year_gap"] == 0]
        consec_year = group[group["year_gap"] == 1]

        # Compute ratios for same-year and consecutive-year separately
        same_result = _compute_ratio_for_group(same_year) if len(same_year) >= MIN_TRANSITION_PAIRS else None
        consec_result = _compute_ratio_for_group(consec_year) if len(consec_year) >= MIN_TRANSITION_PAIRS else None

        # Determine the combined factor by blending same-year and consecutive-year
        if same_result is not None and consec_result is not None:
            same_factor, same_n, same_ci_low, same_ci_high = same_result
            consec_factor, consec_n, consec_ci_low, consec_ci_high = consec_result
            combined_factor = SAME_YEAR_BLEND_WEIGHT * same_factor + CONSEC_YEAR_BLEND_WEIGHT * consec_factor
            total_n = same_n + consec_n
            # Blend confidence intervals proportionally
            combined_ci_low = SAME_YEAR_BLEND_WEIGHT * same_ci_low + CONSEC_YEAR_BLEND_WEIGHT * consec_ci_low
            combined_ci_high = SAME_YEAR_BLEND_WEIGHT * same_ci_high + CONSEC_YEAR_BLEND_WEIGHT * consec_ci_high
        elif same_result is not None:
            combined_factor, total_n, combined_ci_low, combined_ci_high = same_result
        elif consec_result is not None:
            combined_factor, total_n, combined_ci_low, combined_ci_high = consec_result
        else:
            # Fall back to using all transitions together
            all_result = _compute_ratio_for_group(group)
            if all_result is None:
                logger.info(
                    "Skipping %s -> %s: insufficient pairs (need %d)",
                    lower, higher, MIN_TRANSITION_PAIRS,
                )
                continue
            combined_factor, total_n, combined_ci_low, combined_ci_high = all_result

        # Compute summary stats on full (filtered) data for logging
        all_ratios = (group["higher_metric"] / group["lower_metric"]).values
        all_weights = np.minimum(group["lower_volume"].values, group["higher_volume"].values).astype(float)
        all_ratios_filt, all_weights_filt = _filter_outliers_iqr(all_ratios, all_weights)

        factors[(lower, higher)] = {
            "factor": combined_factor,
            "n_pairs": total_n,
            "n_same_year": len(same_year),
            "n_consec_year": len(consec_year),
            "median_ratio": float(np.median(all_ratios_filt)) if len(all_ratios_filt) > 0 else float("nan"),
            "mean_ratio": float(np.average(all_ratios_filt, weights=all_weights_filt)) if len(all_ratios_filt) > 0 else float("nan"),
            "confidence_low": combined_ci_low,
            "confidence_high": combined_ci_high,
        }

        logger.info(
            "%s factor %s -> %s: %.4f [%.4f, %.4f] (n=%d, same_yr=%d, consec_yr=%d, mean=%.4f)",
            metric_type, lower, higher, combined_factor,
            combined_ci_low, combined_ci_high,
            total_n, len(same_year), len(consec_year),
            factors[(lower, higher)]["mean_ratio"],
        )

    return factors


# ---------------------------------------------------------------------------
# Chain factors to MLB scale
# ---------------------------------------------------------------------------


def chain_to_mlb(
    adjacent_factors: dict[tuple[str, str], dict],
    level_averages: dict[str, float],
    metric_type: str = "batting",
) -> dict[str, float]:
    """Compute MiLBe factors using a hybrid approach.

    Method: use league-average ratios as the primary factor, then adjust using
    transition data to account for quality-of-competition differences that
    league averages alone can't capture.

    For batting (wOBA):
      Base factor: avg_wOBA[MLB] / avg_wOBA[level]
      This captures the overall difficulty gap.
      Transition adjustment: tunes the base factor using observed same-player
      performance changes between adjacent levels.

    For pitching (FIP):
      Base factor: avg_FIP[MLB] / avg_FIP[level]
      Factor > 1 for lower levels (pitchers face weaker batters, so their
      FIP needs inflation to reflect MLB-level competition).

    Blending weights are adaptive based on sample size: more transition data
    means higher weight on transitions (50% at minimum, up to 90% max).

    The final factor = base_factor * transition_adjustment, where the
    transition adjustment accounts for the portion of the gap not explained
    by the league averages (e.g., park effects, umpire tendencies, ball).
    """
    mlb_avg = level_averages.get("MLB")
    if mlb_avg is None or mlb_avg == 0:
        logger.error("No MLB average for %s, cannot compute factors", metric_type)
        return {"MLB": 1.0}

    mlb_factors = {}
    for level in LEVEL_ORDER:
        lvl_avg = level_averages.get(level)
        if lvl_avg is None or lvl_avg == 0:
            continue
        mlb_factors[level] = mlb_avg / lvl_avg

    # Apply transition-based adjustment for adjacent pairs.
    # MUST iterate top-down (AAA->MLB first, then AA->AAA, ..., Rookie->A) so that
    # each lower level's factor is computed from the already-adjusted higher level.
    ordered_pairs = list(reversed(ADJACENT_PAIRS))
    for lower, higher in ordered_pairs:
        info = adjacent_factors.get((lower, higher))
        if info is None or lower not in mlb_factors or higher not in mlb_factors:
            continue

        step_from_avgs = mlb_factors[lower] / mlb_factors[higher]
        step_from_trans = info["factor"]
        n_transitions = info["n_pairs"]

        # Adaptive blending: more transition data = higher weight on transitions.
        # At MIN_TRANSITION_PAIRS (25), weight is 50/50.
        # Each additional pair adds 1% to transition weight, capped at 90%.
        trans_weight = min(0.90, 0.50 + (n_transitions - MIN_TRANSITION_PAIRS) * 0.01)
        avg_weight = 1.0 - trans_weight

        blended_step = avg_weight * step_from_avgs + trans_weight * step_from_trans
        mlb_factors[lower] = blended_step * mlb_factors[higher]

        logger.info(
            "  %s: avg_step=%.4f trans_step=%.4f blended=%.4f (trans_wt=%.2f) -> factor=%.4f",
            lower, step_from_avgs, step_from_trans, blended_step, trans_weight,
            mlb_factors[lower],
        )

    return mlb_factors


# ---------------------------------------------------------------------------
# Build MiLBeResult objects with confidence intervals
# ---------------------------------------------------------------------------


def build_milbe_results(
    mlb_factors: dict[str, float],
    adjacent_factors: dict[tuple[str, str], dict],
) -> dict[str, MiLBeResult]:
    """Build MiLBeResult objects for each level, including confidence intervals.

    For levels where we have direct adjacent-factor data, the confidence interval
    is derived from the bootstrap CI of the adjacent transition ratios. For levels
    computed purely from league averages, a wider default CI is used.
    """
    results = {}

    for level in LEVEL_ORDER:
        factor = mlb_factors.get(level)
        if factor is None:
            continue

        # Gather transition info for pairs involving this level
        total_n = 0
        ci_lows = []
        ci_highs = []
        for (lo, hi), info in adjacent_factors.items():
            if lo == level or hi == level:
                total_n += info["n_pairs"]
                ci_lows.append(info.get("confidence_low", factor * 0.9))
                ci_highs.append(info.get("confidence_high", factor * 1.1))

        if ci_lows:
            # Use the widest CI range from adjacent pairs as a conservative estimate
            # scaled to the chained factor
            avg_ci_low_ratio = np.mean([cl / max(info["factor"], 1e-6)
                                         for (lo, hi), info in adjacent_factors.items()
                                         if (lo == level or hi == level)
                                         for cl in [info.get("confidence_low", info["factor"] * 0.9)]])
            avg_ci_high_ratio = np.mean([ch / max(info["factor"], 1e-6)
                                          for (lo, hi), info in adjacent_factors.items()
                                          if (lo == level or hi == level)
                                          for ch in [info.get("confidence_high", info["factor"] * 1.1)]])
            confidence_low = factor * avg_ci_low_ratio
            confidence_high = factor * avg_ci_high_ratio
        else:
            # No transition data: use 10% default range
            confidence_low = factor * 0.90
            confidence_high = factor * 1.10

        results[level] = MiLBeResult(
            factor=factor,
            n_transitions=total_n,
            confidence_low=confidence_low,
            confidence_high=confidence_high,
        )

    return results


# ---------------------------------------------------------------------------
# Apply MiLBe factors to compute translated stats
# ---------------------------------------------------------------------------


def apply_milbe_batting(df: pd.DataFrame, factors: dict[str, float]) -> pd.DataFrame:
    result = df.copy()
    result["milbe_factor"] = result["level"].map(factors)
    result["milbe_woba"] = result["woba"] * result["milbe_factor"]
    return result


def apply_milbe_pitching(df: pd.DataFrame, factors: dict[str, float]) -> pd.DataFrame:
    result = df.copy()
    result["milbe_factor"] = result["level"].map(factors)
    result["milbe_fip"] = result["fip"] * result["milbe_factor"]
    return result


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_milbe_engine() -> dict:
    """Run the full MiLBe pipeline.

    Returns dict with batting_factors, pitching_factors, DataFrames, transition data,
    and MiLBeResult objects with confidence intervals.
    """
    logger.info("Loading batting seasons...")
    bat_df = load_batting_seasons()
    logger.info("Loaded %d batting seasons (%d players)",
                len(bat_df), bat_df["player_id"].nunique() if len(bat_df) else 0)

    logger.info("Loading pitching seasons...")
    pitch_df = load_pitching_seasons()
    logger.info("Loaded %d pitching seasons (%d players)",
                len(pitch_df), pitch_df["player_id"].nunique() if len(pitch_df) else 0)

    # Find transitions
    logger.info("Finding batting transitions (adjacent levels only)...")
    bat_trans = find_batting_transitions(bat_df)
    logger.info("Found %d batting transitions", len(bat_trans))

    logger.info("Finding pitching transitions (adjacent levels only)...")
    pitch_trans = find_pitching_transitions(pitch_df)
    logger.info("Found %d pitching transitions", len(pitch_trans))

    # Compute adjacent factors
    logger.info("Computing batting conversion factors...")
    bat_adj = compute_adjacent_factors(bat_trans, "batting")

    logger.info("Computing pitching conversion factors...")
    pitch_adj = compute_adjacent_factors(pitch_trans, "pitching")

    # Compute PA/IP-weighted league averages per level
    logger.info("Computing league averages per level...")
    bat_avgs = {}
    for level, group in bat_df.groupby("level"):
        bat_avgs[level] = float(np.average(group["woba"], weights=group["pa"]))
        logger.info("  Batting avg wOBA at %s: %.3f", level, bat_avgs[level])

    pitch_avgs = {}
    for level, group in pitch_df.groupby("level"):
        pitch_avgs[level] = float(np.average(group["fip"], weights=group["ip"]))
        logger.info("  Pitching avg FIP at %s: %.3f", level, pitch_avgs[level])

    # Chain to MLB using hybrid approach
    logger.info("Computing batting MiLBe factors (hybrid)...")
    bat_mlb = chain_to_mlb(bat_adj, bat_avgs, "batting")
    for level in LEVEL_ORDER:
        logger.info("  Batting %s: %.4f", level, bat_mlb.get(level, float("nan")))

    logger.info("Computing pitching MiLBe factors (hybrid)...")
    pitch_mlb = chain_to_mlb(pitch_adj, pitch_avgs, "pitching")
    for level in LEVEL_ORDER:
        logger.info("  Pitching %s: %.4f", level, pitch_mlb.get(level, float("nan")))

    # Build MiLBeResult objects with confidence intervals
    bat_results = build_milbe_results(bat_mlb, bat_adj)
    pitch_results = build_milbe_results(pitch_mlb, pitch_adj)

    for level, res in bat_results.items():
        logger.info("  Batting %s: %.4f [%.4f, %.4f] (n=%d)",
                     level, res.factor, res.confidence_low, res.confidence_high, res.n_transitions)
    for level, res in pitch_results.items():
        logger.info("  Pitching %s: %.4f [%.4f, %.4f] (n=%d)",
                     level, res.factor, res.confidence_low, res.confidence_high, res.n_transitions)

    # Apply factors
    milbe_bat = apply_milbe_batting(bat_df, bat_mlb)
    milbe_pitch = apply_milbe_pitching(pitch_df, pitch_mlb)

    return {
        "batting_factors": bat_mlb,
        "pitching_factors": pitch_mlb,
        "batting_adjacent": bat_adj,
        "pitching_adjacent": pitch_adj,
        "batting_df": milbe_bat,
        "pitching_df": milbe_pitch,
        "batting_transitions": bat_trans,
        "pitching_transitions": pitch_trans,
        "batting_results": {k: v.to_dict() for k, v in bat_results.items()},
        "pitching_results": {k: v.to_dict() for k, v in pitch_results.items()},
    }


# ===========================================================================
# Per-league × per-season engine (WTS-style)
#
# Instead of one factor per level, solve for one factor per (league, year).
# This captures run-environment and competition variation across leagues and
# across seasons (e.g. Cal League 2021 vs 2024 play very differently).
#
# Method: weighted least-squares in log space.
#
#   For a player with raw wOBA r_A in (league A, year Y_A) and r_B in
#   (league B, year Y_B), the MiLBe wOBA should be roughly equal:
#         r_A * factor_A  ≈  r_B * factor_B
#         log(factor_A) - log(factor_B) = log(r_B) - log(r_A)
#
#   Pin log(factor) = 0 for MLB (AL, NL) in every year as anchors.
#   Weight each equation by sqrt(PA_A * PA_B) (down-weight small samples).
#   Cross-year pairs get a lower weight to reflect development noise.
# ===========================================================================

# Leagues pinned as MLB (factor = 1.0 every year)
MLB_LEAGUES = {"American League", "National League"}

# Foreign-pro league codes (matches BR's lg_ID values used by
# ``international_ingest``). When ``include_foreign_pro=True``, the
# WLS loaders union international_* rows into the season feed so the
# factor solver can compute equivalency factors for these leagues
# from observed foreign-pro→MLB transitions (Darvish JPPL→MLB, Ryu
# KBO→MLB, etc.). Tier 6D #20.
FOREIGN_PRO_LEAGUES = {"JPCL", "JPPL", "KBO", "CPBL", "LMB"}

# Approximate MiLB-equivalent level for each foreign-pro league —
# used to populate the ``level`` column when international rows are
# unioned into the season feed. The factor solver itself doesn't use
# the level (it solves per (league, year) cell), but downstream
# chain logic and feature aggregation key on level.
FOREIGN_PRO_LEVEL_EQUIV = {
    "JPCL": "AAA",  # NPB Central League
    "JPPL": "AAA",  # NPB Pacific League
    "KBO":  "AAA",  # CLAUDE.md says AA-to-AAA; AAA is closer
    "CPBL": "AA",
    "LMB":  "AA",
}

# Year-gap weighting for transition pairs (same-year is most reliable)
YEAR_GAP_WEIGHT = {0: 1.0, 1: 0.4}

# Minimum counts for a (league, year) cell to use its solved factor (else
# fall back to same-league multi-year mean, then to level mean).
MIN_TRANSITIONS_CELL = 15
MIN_PLAYERS_CELL = 10

# Foreign-pro thresholds — Wave 3 #2 (2026-05-06). NPB / KBO / CPBL /
# LMB transitions to MLB are inherently rare (3-5 marquee NPB→MLB
# signings per year at peak), so the domestic 15-transition threshold
# can never be met. The result was every foreign-pro cell falling back
# to a level-equivalence prior, producing identical factors across
# JPCL / JPPL / KBO regardless of league strength. Lowering to 3
# transitions / 3 players for foreign-pro leagues lets the WLS solver
# fit factors directly from the real Darvish/Tanaka/Yamamoto/Senga/
# Ryu/Maeda transitions (43 JPCL, 47 JPPL, 23 KBO, 15 CPBL, 2 LMB
# players with both InternationalSeason and MLB Season rows in the DB
# as of 2026-05-06).
MIN_TRANSITIONS_CELL_FOREIGN_PRO = 3
MIN_PLAYERS_CELL_FOREIGN_PRO = 3


def _load_international_batting_as_seasons(
    session, as_of_year: int | None = None,
) -> pd.DataFrame:
    """Load international_batting_stats joined to international_seasons,
    shaped to match the column layout of ``load_batting_seasons_by_league``.

    The WLS factor solver doesn't care which physical table a row came
    from — it only needs (player_id, year, league, level, age, pa, …).
    We synthesize ``level`` from ``FOREIGN_PRO_LEVEL_EQUIV`` and use the
    foreign-pro league code in the ``league`` slot so the solver treats
    JPCL / JPPL / KBO / CPBL / LMB as first-class leagues. Tier 6D #20.
    """
    stmt = (
        select(
            InternationalSeason.id, InternationalSeason.player_id,
            InternationalSeason.year, InternationalSeason.league_code,
            InternationalSeason.age,
            InternationalBattingStats.pa, InternationalBattingStats.ab,
            InternationalBattingStats.hits, InternationalBattingStats.doubles,
            InternationalBattingStats.triples, InternationalBattingStats.home_runs,
            InternationalBattingStats.walks, InternationalBattingStats.strikeouts,
            InternationalBattingStats.hbp,
        )
        .join(InternationalSeason.batting)
        .where(InternationalBattingStats.pa >= MIN_PA_BATTING)
    )
    if as_of_year is not None:
        stmt = stmt.where(InternationalSeason.year <= as_of_year)
    rows = session.execute(stmt).all()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "season_id", "player_id", "year", "league", "age",
        "pa", "ab", "hits", "doubles", "triples", "home_runs",
        "walks", "strikeouts", "hbp",
    ])
    df["level"] = df["league"].map(FOREIGN_PRO_LEVEL_EQUIV)
    return df[[
        "season_id", "player_id", "year", "league", "level", "age",
        "pa", "ab", "hits", "doubles", "triples", "home_runs",
        "walks", "strikeouts", "hbp",
    ]]


def load_batting_seasons_by_league(
    session=None,
    as_of_year: int | None = None,
    include_foreign_pro: bool = True,
) -> pd.DataFrame:
    """Load batting seasons keyed on (player, year, league) for the WLS fit.

    If ``as_of_year`` is given, seasons strictly after that year are
    excluded — used by walk-forward validation to freeze factors with no
    look-ahead into the holdout period.

    If ``include_foreign_pro`` is True (default), international_* rows
    (NPB / KBO / CPBL / LMB) are unioned in so the solver computes
    factors for those leagues from observed foreign-pro→MLB transitions.
    """
    own = session is None
    if own:
        session = Session()
    try:
        stmt = (
            select(
                Season.id, Season.player_id, Season.year, Season.league,
                Season.level, Season.age,
                BattingStats.pa, BattingStats.ab, BattingStats.hits,
                BattingStats.doubles, BattingStats.triples,
                BattingStats.home_runs, BattingStats.walks,
                BattingStats.strikeouts, BattingStats.hbp,
            )
            .join(Season.batting)
            .where(BattingStats.pa >= MIN_PA_BATTING)
            .where(Season.league.is_not(None))
        )
        if as_of_year is not None:
            stmt = stmt.where(Season.year <= as_of_year)
        rows = session.execute(stmt).all()
        intl_df = (
            _load_international_batting_as_seasons(session, as_of_year)
            if include_foreign_pro else pd.DataFrame()
        )
    finally:
        if own:
            session.close()

    if not rows and intl_df.empty:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "season_id", "player_id", "year", "league", "level", "age",
        "pa", "ab", "hits", "doubles", "triples", "home_runs",
        "walks", "strikeouts", "hbp",
    ])
    if not intl_df.empty:
        df = pd.concat([df, intl_df], ignore_index=True)
    df["woba"] = df.apply(
        lambda r: calc_woba(BattingLine(
            pa=int(r.pa), ab=int(r.ab), hits=int(r.hits),
            doubles=int(r.doubles), triples=int(r.triples),
            home_runs=int(r.home_runs), walks=int(r.walks),
            strikeouts=int(r.strikeouts), hbp=int(r.hbp or 0),
        )),
        axis=1,
    )
    # Keep only rows with a positive wOBA (log domain)
    df = df[df["woba"] > 0].reset_index(drop=True)
    return df


def _load_international_pitching_as_seasons(
    session, as_of_year: int | None = None,
) -> pd.DataFrame:
    """Pitching analog of ``_load_international_batting_as_seasons``."""
    stmt = (
        select(
            InternationalSeason.id, InternationalSeason.player_id,
            InternationalSeason.year, InternationalSeason.league_code,
            InternationalSeason.age,
            InternationalPitchingStats.ip,
            InternationalPitchingStats.hits_allowed,
            InternationalPitchingStats.earned_runs,
            InternationalPitchingStats.walks,
            InternationalPitchingStats.strikeouts,
            InternationalPitchingStats.home_runs_allowed,
        )
        .join(InternationalSeason.pitching)
        .where(InternationalPitchingStats.ip >= MIN_IP_PITCHING)
    )
    if as_of_year is not None:
        stmt = stmt.where(InternationalSeason.year <= as_of_year)
    rows = session.execute(stmt).all()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "season_id", "player_id", "year", "league", "age",
        "ip", "hits_allowed", "earned_runs", "walks",
        "strikeouts", "home_runs_allowed",
    ])
    df["level"] = df["league"].map(FOREIGN_PRO_LEVEL_EQUIV)
    return df[[
        "season_id", "player_id", "year", "league", "level", "age",
        "ip", "hits_allowed", "earned_runs", "walks",
        "strikeouts", "home_runs_allowed",
    ]]


def load_pitching_seasons_by_league(
    session=None,
    as_of_year: int | None = None,
    include_foreign_pro: bool = True,
) -> pd.DataFrame:
    """Load pitching seasons keyed on (player, year, league) for the WLS fit.

    ``as_of_year`` works the same way as in ``load_batting_seasons_by_league``.
    ``include_foreign_pro`` unions in international_* (Tier 6D #20).
    """
    own = session is None
    if own:
        session = Session()
    try:
        stmt = (
            select(
                Season.id, Season.player_id, Season.year, Season.league,
                Season.level, Season.age,
                PitchingStats.ip, PitchingStats.hits_allowed,
                PitchingStats.earned_runs, PitchingStats.walks,
                PitchingStats.strikeouts, PitchingStats.home_runs_allowed,
            )
            .join(Season.pitching)
            .where(PitchingStats.ip >= MIN_IP_PITCHING)
            .where(Season.league.is_not(None))
        )
        if as_of_year is not None:
            stmt = stmt.where(Season.year <= as_of_year)
        rows = session.execute(stmt).all()
        intl_df = (
            _load_international_pitching_as_seasons(session, as_of_year)
            if include_foreign_pro else pd.DataFrame()
        )
    finally:
        if own:
            session.close()

    if not rows and intl_df.empty:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "season_id", "player_id", "year", "league", "level", "age",
        "ip", "hits_allowed", "earned_runs", "walks",
        "strikeouts", "home_runs_allowed",
    ])
    if not intl_df.empty:
        df = pd.concat([df, intl_df], ignore_index=True)
    df["fip"] = df.apply(
        lambda r: calc_fip(PitchingLine(
            ip=float(r.ip), hits_allowed=int(r.hits_allowed),
            earned_runs=int(r.earned_runs), walks=int(r.walks),
            strikeouts=int(r.strikeouts),
            home_runs_allowed=int(r.home_runs_allowed),
        )),
        axis=1,
    )
    df = df[df["fip"] > 0].reset_index(drop=True)

    # K/BB ratio — a secondary pitcher metric for MiLBe. FIP is HR-noisy
    # at minor-league sample sizes (one random long fly ball in 40 IP
    # swings FIP by ~0.6 runs). K/BB is denominated in events that
    # accumulate faster and are more within the pitcher's control, so it
    # converges on true-talent level-difficulty faster at low samples.
    # Guard against zero-walk seasons by flooring walks at 1.
    df["kbb"] = df["strikeouts"] / df["walks"].clip(lower=1)
    df = df[df["kbb"] > 0].reset_index(drop=True)
    return df


def _age_weight(
    age_a: float | None, level_a: str | None,
    age_b: float | None, level_b: str | None,
    typical_age: dict[str, float],
    sigma: float = AGE_WEIGHT_SIGMA,
) -> float:
    """Gaussian decay on how far either endpoint's age deviates from
    the typical age at its level. 1.0 for on-age moves, tapering as
    either side gets older/younger than expected."""
    if age_a is None or age_b is None or pd.isna(age_a) or pd.isna(age_b):
        return 1.0
    ta_a = typical_age.get(str(level_a)) if level_a else None
    ta_b = typical_age.get(str(level_b)) if level_b else None
    if ta_a is None or ta_b is None:
        return 1.0
    dev = max(abs(float(age_a) - ta_a), abs(float(age_b) - ta_b))
    return float(np.exp(-((dev / sigma) ** 2)))


def _build_transition_equations(
    df: pd.DataFrame,
    metric_col: str,
    volume_col: str,
    typical_age: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build per-player transition equations for the WLS system.

    For every pair of (league, year) stints by the same player within 1 year
    of each other, emit a row with: leagues, years, metrics, weight, and
    — for selection-bias correction — the level-rank pair (`edge`) and
    the chronological direction ("promotion" / "demotion"). Transition
    weight is volume × year-gap × (optional) age-weight.
    """
    # Build a (league, year) -> level map so we can tag each equation with
    # its edge and direction without re-scanning the DataFrame.
    level_lookup: dict[tuple[str, int], str] = {}
    if "level" in df.columns:
        for row in df[["league", "year", "level"]].itertuples(index=False):
            level_lookup[(str(row.league), int(row.year))] = str(row.level)

    has_age = "age" in df.columns
    age_ref = typical_age if typical_age is not None else _TYPICAL_AGE_AT_LEVEL

    rows = []
    for _, group in df.groupby("player_id"):
        cols = ["year", "league", metric_col, volume_col]
        if has_age:
            cols.append("age")
        seasons = group[cols].values
        n = len(seasons)
        for i in range(n):
            y_i, l_i, m_i, v_i = seasons[i][:4]
            a_i = seasons[i][4] if has_age else None
            for j in range(i + 1, n):
                y_j, l_j, m_j, v_j = seasons[j][:4]
                a_j = seasons[j][4] if has_age else None
                gap = abs(int(y_j) - int(y_i))
                if gap > 1:
                    continue
                if l_i == l_j and y_i == y_j:
                    continue  # same cell — no information
                # Skip if same league same year with different volumes
                # (multiple stints — shouldn't happen post-aggregation)
                if l_i == l_j:
                    continue

                weight_volume = float(min(v_i, v_j))
                weight = weight_volume * YEAR_GAP_WEIGHT.get(gap, 0.0)
                if weight <= 0:
                    continue

                lvl_i = level_lookup.get((str(l_i), int(y_i)))
                lvl_j = level_lookup.get((str(l_j), int(y_j)))
                r_i = LEVEL_RANK.get(lvl_i) if lvl_i else None
                r_j = LEVEL_RANK.get(lvl_j) if lvl_j else None
                if r_i is None or r_j is None or r_i == r_j:
                    edge = None
                    direction = None
                else:
                    lo_lvl, hi_lvl = (lvl_i, lvl_j) if r_i < r_j else (lvl_j, lvl_i)
                    edge = f"{lo_lvl}->{hi_lvl}"
                    # Chronology decides direction; same-year is a
                    # promotion by convention (mid-season callups dominate).
                    if int(y_i) < int(y_j):
                        earlier_rank, later_rank = r_i, r_j
                    elif int(y_j) < int(y_i):
                        earlier_rank, later_rank = r_j, r_i
                    else:
                        earlier_rank = min(r_i, r_j)
                        later_rank = max(r_i, r_j)
                    direction = ("promotion" if later_rank > earlier_rank
                                 else "demotion")

                if has_age:
                    weight *= _age_weight(a_i, lvl_i, a_j, lvl_j, age_ref)

                rows.append((
                    str(l_i), int(y_i), float(m_i),
                    str(l_j), int(y_j), float(m_j),
                    weight, edge, direction,
                ))

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=[
        "league_a", "year_a", "metric_a",
        "league_b", "year_b", "metric_b",
        "weight", "edge", "direction",
    ])


def _balance_direction_weights(
    equations: pd.DataFrame,
    cap: float = DIRECTION_BALANCE_CAP,
) -> pd.DataFrame:
    """Upweight minority-direction equations per edge.

    At Rookie→A there are ~32 promotions per demotion. Leaving the WLS
    solve raw makes the fit effectively promotion-only. This function
    multiplies each equation's weight by `min(cap, w_opposite / w_self)`
    for the minority side, so promotion and demotion contribute roughly
    equal total weight per edge — capped so one demotion can't eclipse
    1,000 promotions.
    """
    if equations.empty or "direction" not in equations.columns:
        return equations
    eq = equations.copy()
    # Total base weight per (edge, direction)
    totals = (
        eq.dropna(subset=["edge", "direction"])
          .groupby(["edge", "direction"])["weight"].sum()
          .unstack(fill_value=0.0)
    )
    if totals.empty:
        return equations

    def _mult(row):
        edge, direction = row["edge"], row["direction"]
        if edge is None or direction is None or edge not in totals.index:
            return 1.0
        w_self = totals.at[edge, direction] if direction in totals.columns else 0.0
        opposite = "demotion" if direction == "promotion" else "promotion"
        w_opp = totals.at[edge, opposite] if opposite in totals.columns else 0.0
        if w_self <= 0 or w_opp <= 0 or w_self >= w_opp:
            return 1.0
        return min(cap, w_opp / w_self)

    eq["direction_balance_mult"] = eq.apply(_mult, axis=1)
    eq["weight"] = eq["weight"] * eq["direction_balance_mult"]
    return eq


def diagnose_transition_selection(
    agg: pd.DataFrame,
    metric: str,
    volume: str,
) -> pd.DataFrame:
    """For each adjacent-level edge, split transitions into promotions and
    demotions and report the implied per-PA/IP-weighted-median ratio
    (higher-level metric / lower-level metric).

    If the two directions imply materially different ratios, the symmetric
    fit carries a selection bias: promoted cohorts are upper-tail at the
    lower level, demoted cohorts are upper-tail at the lower level from
    the other direction, and averaging them isn't a substitute for
    correcting the bias.

    Same-year transitions are classified as promotions (mid-season
    promotions dominate demotions in practice).
    """
    rows = []
    for _, group in agg.groupby("player_id"):
        seasons = group[[
            "year", "league", "level", metric, volume,
        ]].values
        n = len(seasons)
        pid = group["player_id"].iloc[0]
        for i in range(n):
            y_i, l_i, lvl_i, m_i, v_i = seasons[i]
            for j in range(i + 1, n):
                y_j, l_j, lvl_j, m_j, v_j = seasons[j]
                gap = abs(int(y_j) - int(y_i))
                if gap > 1:
                    continue
                if l_i == l_j:
                    continue
                r_i = LEVEL_RANK.get(lvl_i)
                r_j = LEVEL_RANK.get(lvl_j)
                if r_i is None or r_j is None:
                    continue
                if abs(r_i - r_j) != 1:
                    continue

                # Classify direction by chronology.
                if int(y_i) < int(y_j):
                    earlier_rank, later_rank = r_i, r_j
                elif int(y_j) < int(y_i):
                    earlier_rank, later_rank = r_j, r_i
                else:
                    # Same year: treat as promotion by convention.
                    earlier_rank, later_rank = min(r_i, r_j), max(r_i, r_j)
                direction = "promotion" if later_rank > earlier_rank else "demotion"

                # Identify which side is lower vs higher by level rank.
                if r_i < r_j:
                    lo_metric, hi_metric = float(m_i), float(m_j)
                    lo_vol, hi_vol = float(v_i), float(v_j)
                    lo_lvl, hi_lvl = str(lvl_i), str(lvl_j)
                else:
                    lo_metric, hi_metric = float(m_j), float(m_i)
                    lo_vol, hi_vol = float(v_j), float(v_i)
                    lo_lvl, hi_lvl = str(lvl_j), str(lvl_i)

                if lo_metric <= 0 or hi_metric <= 0:
                    continue
                ratio = hi_metric / lo_metric
                weight = min(lo_vol, hi_vol) * YEAR_GAP_WEIGHT.get(gap, 0.0)
                if weight <= 0:
                    continue
                rows.append({
                    "edge": f"{lo_lvl}->{hi_lvl}",
                    "direction": direction,
                    "player_id": int(pid),
                    "ratio": ratio,
                    "weight": weight,
                })

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)

    def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
        order = np.argsort(values)
        v, w = values[order], weights[order]
        cum = np.cumsum(w)
        cutoff = cum[-1] / 2.0
        idx = np.searchsorted(cum, cutoff)
        return float(v[min(idx, len(v) - 1)])

    def _weighted_geomean(values: np.ndarray, weights: np.ndarray) -> float:
        log_vals = np.log(values)
        return float(np.exp(np.sum(log_vals * weights) / np.sum(weights)))

    out = []
    for (edge, direction), g in df.groupby(["edge", "direction"]):
        values = g["ratio"].values
        weights = g["weight"].values
        out.append({
            "edge": edge,
            "direction": direction,
            "n_transitions": int(len(g)),
            "n_players": int(g["player_id"].nunique()),
            "weighted_median_ratio": _weighted_median(values, weights),
            "weighted_geomean_ratio": _weighted_geomean(values, weights),
        })
    return pd.DataFrame(out).sort_values(["edge", "direction"]).reset_index(drop=True)


def _solve_factors_wls(
    equations: pd.DataFrame,
    cells: list[tuple[str, int]],
    anchor_leagues: set[str] = MLB_LEAGUES,
    anchor_weight: float = 1e6,
) -> dict[tuple[str, int], float]:
    """Weighted least-squares solve for log-factors.

    Args:
        equations: DataFrame with league_a, year_a, metric_a, league_b, year_b,
                   metric_b, weight columns.
        cells: list of (league, year) cells to estimate.
        anchor_leagues: leagues pinned at factor = 1.0 in each year.

    Returns:
        dict of (league, year) -> factor.
    """
    if equations.empty or not cells:
        return {}

    cell_idx = {cell: i for i, cell in enumerate(cells)}
    n_cells = len(cells)

    # Pre-collect rows
    rows_i, rows_j, rows_data, rows_rhs, rows_w = [], [], [], [], []
    for idx, row in enumerate(equations.itertuples(index=False)):
        ca = (row.league_a, row.year_a)
        cb = (row.league_b, row.year_b)
        if ca not in cell_idx or cb not in cell_idx:
            continue
        # equation: log(f_a) - log(f_b) = log(metric_b) - log(metric_a)
        rhs = np.log(row.metric_b) - np.log(row.metric_a)
        rows_i.append(idx)
        rows_j.append(cell_idx[ca])
        rows_data.append(+1.0)
        rows_i.append(idx)
        rows_j.append(cell_idx[cb])
        rows_data.append(-1.0)
        rows_rhs.append(rhs)
        rows_w.append(row.weight)

    n_obs = len(rows_rhs)
    # Anchor rows: pin log-factor = 0 for MLB leagues in each year
    anchor_year_set = sorted({y for _, y in cells})
    n_anchors = 0
    for league in anchor_leagues:
        for year in anchor_year_set:
            cell = (league, year)
            if cell not in cell_idx:
                continue
            row_id = n_obs + n_anchors
            rows_i.append(row_id)
            rows_j.append(cell_idx[cell])
            rows_data.append(1.0)
            rows_rhs.append(0.0)
            rows_w.append(anchor_weight)
            n_anchors += 1

    total_rows = n_obs + n_anchors
    if total_rows == 0:
        return {}

    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsqr

    A = csr_matrix(
        (np.array(rows_data), (np.array(rows_i), np.array(rows_j))),
        shape=(total_rows, n_cells),
    )
    y_arr = np.array(rows_rhs)
    w_arr = np.sqrt(np.array(rows_w))

    # Weighted LSQR: scale rows by sqrt(weight)
    A_w = A.multiply(w_arr[:, None]).tocsr()
    y_w = y_arr * w_arr

    log_f, *_ = lsqr(A_w, y_w, atol=1e-10, btol=1e-10, iter_lim=5000)
    factors = {}
    for cell, idx in cell_idx.items():
        factors[cell] = float(np.exp(log_f[idx]))
    return factors


_KALMAN_PRIOR_STRENGTH = 30  # effective sample size of the prior-year factor


def _apply_kalman_blend(
    factors: dict[tuple[str, int], float],
    cells: list[tuple[str, int]],
    cell_transitions: dict[tuple[str, int], int],
    cell_players: dict[tuple[str, int], int],
    target_year: int,
    prior_strength: int = _KALMAN_PRIOR_STRENGTH,
) -> tuple[dict[tuple[str, int], float], set[tuple[str, int]]]:
    """Kalman-shrink ``target_year`` factors toward the prior year's
    same-league factor when the current year has partial sample.

    Tier 6B #11 / Wave 3 (shipped 2026-05-06). Mid-season ``target_year``
    cells (e.g. 2026 in May) accumulate transitions slowly — the WLS
    solver returns a noisy point estimate that the existing
    ``_apply_fallbacks`` would replace wholesale with the prior-year
    factor. Kalman blending preserves the partial-sample signal:

        w = n / (n + n0)
        blended = w * fitted_target + (1 - w) * prior_year_factor

    where ``n0 = prior_strength``. As ``n`` grows, the blend slides
    from the prior toward the fitted target. ``n0 = 30`` was picked
    so that ~30 in-season transitions is when we start trusting the
    target year's WLS more than the prior year's anchor.

    Cells with ``n >= MIN_TRANSITIONS_CELL`` are already trusted and
    untouched. Cells with ``n == 0`` are left for ``_apply_fallbacks``.
    Domestic + foreign-pro cells alike — there's no league-specific
    branch because the shrinkage formula is volume-aware.
    """
    blended = dict(factors)
    blended_cells: set[tuple[str, int]] = set()
    for cell in cells:
        league, year = cell
        if year != target_year:
            continue
        n = cell_transitions.get(cell, 0)
        if n == 0:
            continue  # no data to blend — fallback path will handle
        # If already trusted under the appropriate threshold, leave alone.
        min_t = (MIN_TRANSITIONS_CELL_FOREIGN_PRO
                 if league in FOREIGN_PRO_LEAGUES
                 else MIN_TRANSITIONS_CELL)
        if n >= min_t:
            continue
        prior_cell = (league, year - 1)
        prior = factors.get(prior_cell)
        if prior is None or prior <= 0:
            continue  # no anchor; fallback handles
        target = factors.get(cell, 1.0)
        w = float(n) / (float(n) + float(prior_strength))
        blended[cell] = w * target + (1.0 - w) * prior
        blended_cells.add(cell)
    return blended, blended_cells


def _apply_fallbacks(
    factors: dict[tuple[str, int], float],
    cells: list[tuple[str, int]],
    cell_transitions: dict[tuple[str, int], int],
    cell_players: dict[tuple[str, int], int],
    cell_levels: dict[tuple[str, int], str],
    skip_cells: set[tuple[str, int]] | None = None,
) -> tuple[dict[tuple[str, int], float], set[tuple[str, int]]]:
    """Replace sparse-cell factors with safer fallbacks.

    For a cell with too few transitions/players, use (in order of preference):
      1. Nearest prior year's factor in the SAME league (most-recent carry)
      2. Nearest next year's factor in the same league
      3. Mean factor at the same level across recent years
      4. 1.0 as final fallback
    """
    def _thresholds_for(league: str) -> tuple[int, int]:
        """Foreign-pro leagues use looser thresholds because real
        transitions are rare (3-5 NPB→MLB signings/year)."""
        if league in FOREIGN_PRO_LEAGUES:
            return (MIN_TRANSITIONS_CELL_FOREIGN_PRO,
                    MIN_PLAYERS_CELL_FOREIGN_PRO)
        return (MIN_TRANSITIONS_CELL, MIN_PLAYERS_CELL)

    # Trusted factors = cells that met the threshold
    trusted_by_league: dict[str, dict[int, float]] = {}
    trusted_by_level: dict[str, list[tuple[int, float]]] = {}
    for cell, f in factors.items():
        league, _ = cell
        min_t, min_p = _thresholds_for(league)
        if cell_transitions.get(cell, 0) < min_t:
            continue
        if cell_players.get(cell, 0) < min_p:
            continue
        trusted_by_league.setdefault(league, {})[cell[1]] = f
        lvl = cell_levels.get(cell)
        if lvl:
            trusted_by_level.setdefault(lvl, []).append((cell[1], f))

    def _nearest_same_league(league: str, year: int) -> float | None:
        years_avail = trusted_by_league.get(league)
        if not years_avail:
            return None
        # Nearest year — prefer earlier over later for carry-forward, but fall
        # back to any direction.
        prior = [y for y in years_avail if y <= year]
        if prior:
            return years_avail[max(prior)]
        later = sorted(years_avail)
        return years_avail[later[0]]

    def _level_mean_recent(level: str, target_year: int) -> float | None:
        pool = trusted_by_level.get(level)
        if not pool:
            return None
        # Prefer the last 3 years around target
        recent = [(y, f) for y, f in pool if abs(y - target_year) <= 3]
        if not recent:
            recent = pool
        return float(np.mean([f for _, f in recent]))

    fallbacks: set[tuple[str, int]] = set()
    adjusted = dict(factors)
    skip = skip_cells or set()
    for cell in cells:
        if cell in skip:
            # Kalman blended this cell already; preserve the blended
            # value but mark as fallback so the confidence flag stays
            # honest (intermediate trust — partial sample + prior).
            fallbacks.add(cell)
            continue
        nt = cell_transitions.get(cell, 0)
        np_ = cell_players.get(cell, 0)
        league, year = cell
        min_t, min_p = _thresholds_for(league)
        if nt >= min_t and np_ >= min_p:
            continue
        lvl = cell_levels.get(cell)
        replacement = _nearest_same_league(league, year)
        if replacement is None and lvl:
            replacement = _level_mean_recent(lvl, year)
        adjusted[cell] = float(replacement) if replacement is not None else 1.0
        fallbacks.add(cell)
    return adjusted, fallbacks


def run_league_season_engine(
    session=None,
    min_pa_batting: int = MIN_PA_BATTING,
    min_ip_pitching: float = MIN_IP_PITCHING,
    as_of_year: int | None = None,
    balance_directions: bool = True,
) -> dict:
    """Compute per-(league, year) MiLBe factors for both batting and pitching.

    Parameters
    ----------
    as_of_year
        If set, only seasons with ``year <= as_of_year`` feed the WLS fit.
        Used by walk-forward validation to freeze factors at a cutoff so
        the translation applied to a holdout prospect doesn't already know
        about that prospect's season.
    balance_directions
        When True (default), upweight minority-direction transitions per
        edge so promotions and demotions contribute comparable total
        weight. Corrects the survivorship bias at low-level edges where
        promotions otherwise dominate 10-30:1. See
        ``_balance_direction_weights`` and ``DIRECTION_BALANCE_CAP``.

    Returns:
        dict with keys: batting_factors, pitching_factors,
                        batting_df, pitching_df, cell_stats, as_of_year.
    """
    own = session is None
    if own:
        session = Session()
    try:
        if as_of_year is not None:
            logger.info("Loading batting seasons (as of %d)...", as_of_year)
        else:
            logger.info("Loading batting seasons...")
        bat_df = load_batting_seasons_by_league(session, as_of_year=as_of_year)
        logger.info("  %d batting season rows (PA >= %d)", len(bat_df), min_pa_batting)

        logger.info("Loading pitching seasons...")
        pit_df = load_pitching_seasons_by_league(session, as_of_year=as_of_year)
        logger.info("  %d pitching season rows (IP >= %.1f)",
                    len(pit_df), min_ip_pitching)
    finally:
        if own:
            session.close()

    out = {"batting_df": bat_df, "pitching_df": pit_df}
    cell_stats = {}

    # Three factor sets: batting wOBA, pitching FIP, pitching K/BB. The
    # K/BB pass produces a SECOND pitcher factor set we can apply to K-BB%
    # features independently of the HR-noisy FIP signal.
    for kind, df, metric, volume in (
        ("batting", bat_df, "woba", "pa"),
        ("pitching", pit_df, "fip", "ip"),
        ("pitching_kbb", pit_df, "kbb", "ip"),
    ):
        if df.empty:
            out[f"{kind}_factors"] = {}
            continue

        # Aggregate: a player could have multiple stints in same (league, year);
        # combine them by PA/IP-weighted mean. Age is carried through so
        # the transition equations can down-weight age-atypical moves.
        has_age = "age" in df.columns
        agg_kwargs = {"weighted_metric": "sum", volume: "sum"}
        df_for_agg = df.assign(weighted_metric=lambda d: d[metric] * d[volume])
        if has_age:
            df_for_agg = df_for_agg.assign(
                weighted_age=lambda d: d["age"].astype(float) * d[volume]
            )
            agg_kwargs["weighted_age"] = "sum"
        agg = (
            df_for_agg
              .groupby(["player_id", "year", "league", "level"], as_index=False)
              .agg(agg_kwargs)
        )
        agg[metric] = agg["weighted_metric"] / agg[volume]
        if has_age:
            agg["age"] = agg["weighted_age"] / agg[volume]
            agg = agg.drop(columns=["weighted_metric", "weighted_age"])
        else:
            agg = agg.drop(columns=["weighted_metric"])
        agg = agg[agg[metric] > 0].reset_index(drop=True)

        logger.info("[%s] Building transition equations...", kind)
        equations = _build_transition_equations(agg, metric, volume)
        logger.info("[%s]   %d transition equations", kind, len(equations))

        if balance_directions and not equations.empty:
            totals_before = (
                equations.dropna(subset=["edge", "direction"])
                .groupby(["edge", "direction"])["weight"].sum()
                .unstack(fill_value=0.0)
            )
            equations = _balance_direction_weights(equations)
            # Log per-edge lift so it's easy to see which edges got
            # rebalanced (and by how much) without reading code.
            if "promotion" in totals_before.columns and "demotion" in totals_before.columns:
                for edge in totals_before.index:
                    w_p = totals_before.at[edge, "promotion"]
                    w_d = totals_before.at[edge, "demotion"]
                    if w_p > 0 and w_d > 0 and max(w_p, w_d) / min(w_p, w_d) > 1.5:
                        logger.info(
                            "[%s]   edge %-12s base weight promo/demo=%.1fx "
                            "(lift demo by up to %.1fx, cap=%.1f)",
                            kind, edge, w_p / w_d if w_p >= w_d else w_d / w_p,
                            w_p / w_d if w_p >= w_d else w_d / w_p,
                            DIRECTION_BALANCE_CAP,
                        )

        # Every unique (league, year) cell present in the data
        cells = sorted(
            {(r.league, int(r.year)) for r in agg.itertuples(index=False)}
        )
        cell_levels = {}
        for r in agg.itertuples(index=False):
            cell_levels[(r.league, int(r.year))] = r.level

        # Transitions and players per cell
        cell_transitions = {}
        cell_players = {}
        if not equations.empty:
            # Each equation contributes to both cells
            t_counts = (
                pd.concat([
                    equations[["league_a", "year_a"]].rename(
                        columns={"league_a": "league", "year_a": "year"}),
                    equations[["league_b", "year_b"]].rename(
                        columns={"league_b": "league", "year_b": "year"}),
                ])
                .value_counts()
            )
            for (league, year), count in t_counts.items():
                cell_transitions[(league, int(year))] = int(count)

        # Unique player counts per cell
        for (league, year), group in agg.groupby(["league", "year"]):
            cell_players[(league, int(year))] = group["player_id"].nunique()

        logger.info("[%s] Solving WLS for %d cells...", kind, len(cells))
        factors = _solve_factors_wls(equations, cells)

        # Kalman blend partial-sample current-year cells toward the
        # prior year's same-league factor. Tier 6B #11. ``as_of_year``
        # is the implicit target — when None, use the max year seen in
        # the data. ``_apply_fallbacks`` runs after this so the n=0
        # cells (which Kalman skipped) still get carry-forward.
        target_year = (
            int(as_of_year) if as_of_year is not None
            else max((y for _, y in cells), default=0)
        )
        kalman_cells: set[tuple[str, int]] = set()
        if target_year:
            factors, kalman_cells = _apply_kalman_blend(
                factors, cells, cell_transitions, cell_players,
                target_year=target_year,
            )

        # Apply fallbacks (Kalman-blended cells skipped — they keep
        # their partial-sample blend instead of being overwritten by
        # carry-forward).
        factors, fallbacks = _apply_fallbacks(
            factors, cells, cell_transitions, cell_players, cell_levels,
            skip_cells=kalman_cells,
        )
        out[f"{kind}_factors"] = factors

        stats = {}
        for cell in cells:
            stats[cell] = {
                "level": cell_levels.get(cell),
                "factor": factors.get(cell, 1.0),
                "n_transitions": cell_transitions.get(cell, 0),
                "n_players": cell_players.get(cell, 0),
                "is_fallback": cell in fallbacks,
            }
        cell_stats[kind] = stats

    out["cell_stats"] = cell_stats
    out["as_of_year"] = as_of_year
    return out


def save_league_season_factors(
    cell_stats: dict,
    session=None,
    version: str = "v2",
) -> int:
    """Persist per-(league, year) factors into league_season_factors."""
    from diamond_projections.models import LeagueSeasonFactor

    own = session is None
    if own:
        session = Session()
    try:
        # Clear prior version
        session.query(LeagueSeasonFactor).filter_by(version=version).delete()
        total = 0
        now = datetime.utcnow()
        for kind, stats in cell_stats.items():
            for (league, year), info in stats.items():
                session.add(LeagueSeasonFactor(
                    league=league, year=year, stat_type=kind,
                    level=info.get("level"),
                    factor=float(info.get("factor", 1.0)),
                    n_transitions=int(info.get("n_transitions", 0)),
                    n_players=int(info.get("n_players", 0)),
                    is_fallback=bool(info.get("is_fallback", False)),
                    version=version,
                    computed_at=now,
                ))
                total += 1
        session.commit()
        return total
    except Exception:
        session.rollback()
        raise
    finally:
        if own:
            session.close()


def load_league_season_factors(
    session=None,
    version: str = "v2",
) -> dict:
    """Load factors into nested dicts: factors[stat_type][(league, year)] = factor."""
    from diamond_projections.models import LeagueSeasonFactor

    own = session is None
    if own:
        session = Session()
    try:
        rows = session.query(LeagueSeasonFactor).filter_by(version=version).all()
    finally:
        if own:
            session.close()
    out: dict = {"batting": {}, "pitching": {}}
    for r in rows:
        out.setdefault(r.stat_type, {})[(r.league, r.year)] = r.factor
    return out


def load_league_season_fallback_flags(
    session=None,
    version: str = "v2",
) -> dict:
    """Like ``load_league_season_factors`` but returns booleans indicating
    whether each cell's factor came from the WLS solve (False) or a
    fallback (True). Cards built on fallback factors should be flagged
    low-confidence — early-season cells especially are all fallback until
    the year accumulates enough cross-level transitions."""
    from diamond_projections.models import LeagueSeasonFactor

    own = session is None
    if own:
        session = Session()
    try:
        rows = session.query(LeagueSeasonFactor).filter_by(version=version).all()
    finally:
        if own:
            session.close()
    out: dict = {"batting": {}, "pitching": {}}
    for r in rows:
        out.setdefault(r.stat_type, {})[(r.league, r.year)] = bool(r.is_fallback)
    return out


def load_level_year_factors(
    session=None,
    version: str = "v2",
) -> dict:
    """Aggregate (league, year) factors to (level, year), weighted by
    n_players. Used as a fallback for stints with NULL league — common
    on FanGraphs ingest rows that carry only level/aggregate context
    (e.g. college 2025 lines summed across non-D1 play, scattered
    Rookie/AAA rows missing league metadata).

    Returns ``{stat_type: {(level, year): factor}}``.
    """
    from diamond_projections.models import LeagueSeasonFactor

    own = session is None
    if own:
        session = Session()
    try:
        rows = session.query(LeagueSeasonFactor).filter_by(version=version).all()
    finally:
        if own:
            session.close()
    by_cell: dict[str, dict[tuple[str, int], list[tuple[float, float]]]] = {}
    for r in rows:
        if not r.level:
            continue
        by_cell.setdefault(r.stat_type, {}).setdefault(
            (r.level, r.year), []
        ).append((float(r.factor), float(max(r.n_players or 0, 1))))
    out: dict = {}
    for stat_type, cells in by_cell.items():
        agg: dict[tuple[str, int], float] = {}
        for key, pairs in cells.items():
            factors, weights = zip(*pairs)
            agg[key] = float(np.average(factors, weights=weights))
        out[stat_type] = agg
    return out


def derive_level_year_factors_from_cell_stats(
    cell_stats_for_kind: dict[tuple[str, int], dict],
) -> dict[tuple[str, int], float]:
    """Aggregate per-(league, year) cell stats — as returned in
    ``run_league_season_engine``'s ``cell_stats[kind]`` — to per-(level,
    year) factors weighted by ``n_players``. Used by walk-forward
    validation so frozen as-of-year factors and their level fallback
    stay in lockstep (no DB read, no leak)."""
    by_cell: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for (league, year), info in cell_stats_for_kind.items():
        level = info.get("level")
        if not level:
            continue
        factor = float(info.get("factor", 1.0))
        weight = float(max(info.get("n_players", 0) or 0, 1))
        by_cell.setdefault((level, int(year)), []).append((factor, weight))
    out: dict[tuple[str, int], float] = {}
    for key, pairs in by_cell.items():
        factors, weights = zip(*pairs)
        out[key] = float(np.average(factors, weights=weights))
    return out


def get_factor_with_level_fallback(
    factors: dict[tuple[str, int], float],
    level_factors: dict[tuple[str, int], float],
    league: str | None,
    level: str | None,
    year: int,
) -> float:
    """League-first lookup with a level fallback when ``league`` is missing
    or unknown. Falls back along this chain:
      1. (league, year) in factors            — exact match.
      2. Same-league nearest prior year       — carry-forward.
      3. (level, year) in level_factors       — level-aggregated.
      4. Same-level nearest prior year        — level carry-forward.
      5. 1.0                                  — last resort.
    """
    if league:
        if (league, year) in factors:
            return factors[(league, year)]
        candidate_years = sorted(
            y for (lg, y) in factors if lg == league and y <= year
        )
        if candidate_years:
            return factors[(league, candidate_years[-1])]
    if level:
        if (level, year) in level_factors:
            return level_factors[(level, year)]
        candidate_years = sorted(
            y for (lv, y) in level_factors if lv == level and y <= year
        )
        if candidate_years:
            return level_factors[(level, candidate_years[-1])]
    return 1.0


def get_factor_with_fallback(
    factors: dict[tuple[str, int], float],
    league: str,
    year: int,
    latest_year_available: int | None = None,
) -> float:
    """Look up factor, falling back to the same league's nearest prior year,
    then to 1.0. Useful for early-season 2026 where (league, 2026) may be
    sparse — carry forward (league, 2025)."""
    if (league, year) in factors:
        return factors[(league, year)]
    # Find same-league factors and pick the nearest earlier year
    candidate_years = sorted(
        y for (lg, y) in factors if lg == league and y <= year
    )
    if candidate_years:
        return factors[(league, candidate_years[-1])]
    return 1.0


def compute_player_milbe_by_league(
    seasons_df: pd.DataFrame,
    factors: dict[tuple[str, int], float],
    metric_col: str,
    volume_col: str,
    latest_year_available: int | None = None,
) -> pd.DataFrame:
    """Attach MiLBe-translated stats to per-season records and aggregate by
    (player, year) as a PA/IP-weighted mean — the WTS style.

    Returns seasons_df with new columns:
        factor_applied, milbe_{metric}
    plus a separate aggregate DataFrame of (player_id, year, milbe_{metric}).
    """
    if seasons_df.empty:
        return seasons_df
    df = seasons_df.copy()
    df["factor_applied"] = df.apply(
        lambda r: get_factor_with_fallback(
            factors, r["league"], int(r["year"]), latest_year_available,
        ),
        axis=1,
    )
    milbe_col = f"milbe_{metric_col}"
    df[milbe_col] = df[metric_col] * df["factor_applied"]
    return df
