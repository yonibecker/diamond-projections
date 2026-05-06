"""Observed-outcome adjustment for in-MLB prospects (Tier 8).

A Bayesian post-calibration update that lifts probability mass off
``Bust`` for prospects who are already producing in MLB. Sits AFTER
the FV prior in ``app_data._calibrated_project`` so it is the LAST
adjustment before output.

**Why this exists.** The comp model is structurally backward-looking.
A prospect at MLB stage with elite rate stats still has comps who
flamed out at the same dev_stage, dragging P(Bust) up against
rate-stat evidence that screams Elite. The Skenes case is the
canonical failure mode.

**How.** Per-tier Gaussian Naive-Bayes likelihood fit on mature
historical MLBers. Posterior ∝ prior × likelihood^w with
``w = n / (n + n0)`` so a 50-IP hot start can't dominate the prior.
Hard floor: once a player is unambiguously an MLBer (≥500 PA / 200 IP
AND ≥2 WAR) the Bust tier is zeroed and the four MLBer tiers
renormalize.

**Walk-forward freeze.** ``ObservedOutcomeLikelihood.fit`` accepts
``as_of_year`` so the likelihood model is fit only on data ≤ that
year, mirroring the comp/calibrator freezes.

**Excluded.** Pre-MLB prospects (``mlb_pa==0`` / ``mlb_ip==0``) are
returned unchanged — the comp prior is the only signal we have. Two-
way players (≥200 PA AND ≥50 IP) are excluded from the fit pool for
the same reason ``outcomes.py`` excludes them: their rate stats and
WAR mix two roles in a way that distorts per-tier Gaussians.
"""

from __future__ import annotations

import logging
import math
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import select

from diamond_projections.config import CACHE_DIR, MODEL_DIR
from diamond_projections.metrics import BattingLine, PitchingLine, calc_fip, calc_woba
from diamond_projections.model import TIERS, tier_from_outcome
from diamond_projections.models import BattingStats, PitchingStats, Season

logger = logging.getLogger(__name__)


# Hard-floor thresholds. Once a player crosses these the model isn't
# in any meaningful position to claim "they might still bust" — they
# are definitionally an MLBer.
_HARD_FLOOR_HITTER_PA = 500
_HARD_FLOOR_PITCHER_IP = 200
_HARD_FLOOR_WAR = 2.0

# Default shrinkage hyperparameter — tuned via grid search on
# 2016-2019 holdout (see scripts/grid_search_observed_n0.py). ``n`` is
# mlb_pa for hitters and mlb_ip for pitchers; ``w = n / (n + n0)``.
DEFAULT_N0_HITTER = 500.0  # PA
DEFAULT_N0_PITCHER = 200.0  # IP

# Soft-update sample gate. Below this volume, the Bayesian likelihood
# update is SKIPPED — only the hard floor fires. Empirically (grid
# search 2026-05-05): for non-floor prospects with small MLB samples,
# rate-stat-based posterior updates degrade walk-forward AUC vs the
# raw comp prior. Gating at these volumes keeps the soft update
# contribution net-positive without giving up the AUC gain from the
# hard floor. Set DIAMOND_TIER8_SOFT=0 to disable the soft update
# entirely (floor-only mode).
_SOFT_GATE_HITTER_PA = 400
_SOFT_GATE_PITCHER_IP = 50.0

# Two-way exclusion mirrors outcomes.py / features.py.
# Step 6: must mirror outcomes.py (1000, 200) — see outcomes.py
# comment on why the earlier (200, 50) was too loose.
_TWO_WAY_MIN_PA = 1000
_TWO_WAY_MIN_IP = 200.0

# Maturity buffer for the likelihood-fit pool: a player whose first
# MLB year is later than (as_of_year - MATURITY_YEARS) hasn't had
# enough time to accumulate a stable career WAR / tier label.
MATURITY_YEARS = 10

# Per-tier minimum sample size to fit a Gaussian. Below this we skip
# that tier (the likelihood term degenerates to a flat prior — i.e.,
# no update on that tier).
_MIN_TIER_FIT_SAMPLES = 20

# Minimum MLB volume for a player to enter the BUST tier's fit pool.
# Without this, cup-of-coffee guys (5-50 PA on weird rate stats)
# dominate Bust's Gaussian std, making it a catch-all that's compatible
# with any rate-stat profile. The result is a likelihood ratio that
# favors Bust over Platoon-Bench / Starter for any extreme rate stat,
# which is the opposite of what we want. Raising the floor reshapes
# Bust to "real-bust" outcomes (Quad-A players, fading vets).
_BUST_FIT_MIN_PA = 100
_BUST_FIT_MIN_IP = 25.0

# Floor on the per-stat std to avoid divide-by-zero when a tier has
# rate stats that happen to be near-identical in the fit pool.
_STD_FLOOR = 1e-6


HITTER_STAT_KEYS = ("war_per_pa", "woba", "k_pct", "iso")
PITCHER_STAT_KEYS = ("war_per_ip", "fip", "k_pct", "bb_pct")


# ---------------------------------------------------------------------------
# Disk cache for the observed-stats DataFrames. ``compute_observed_mlb_*``
# scans every MLB season for every player; on a 50K-player DB that's
# ~75s. Persisting the result to parquet drops cold-start time for
# Streamlit / generate-cards back near pre-Tier-8 levels. Cache key is
# the same DB-state hash used by features.py so a refresh that changes
# stats invalidates both caches together.
# ---------------------------------------------------------------------------

def _observed_cache_version() -> str:
    """Reuse the features.py cache hash — same DB state changes
    invalidate both. Imported lazily to avoid circular-import risk."""
    from diamond_projections.features import _cache_version
    return _cache_version()


def _observed_cache_path(name: str, as_of_year: int | None) -> Path:
    suffix = "" if as_of_year is None else f"_asof{as_of_year}"
    return CACHE_DIR / f"observed_{name}{suffix}_{_observed_cache_version()}.parquet"


def _load_observed_cache(name: str, as_of_year: int | None) -> pd.DataFrame | None:
    path = _observed_cache_path(name, as_of_year)
    if path.exists():
        logger.info("Loading cached observed_%s from %s", name, path)
        return pd.read_parquet(path)
    # Bootstrap fallback: only the as_of_year=None ("current") variant
    # is shipped in the snapshot, so the other branches still rebuild
    # live. See features._load_cache for the same pattern.
    if as_of_year is None:
        latest = CACHE_DIR / f"observed_{name}_latest.parquet"
        if latest.exists():
            logger.info("Loading bootstrap-shipped observed_%s from %s",
                        name, latest)
            df = pd.read_parquet(latest)
            try:
                df.to_parquet(path, index=False)
            except OSError:
                pass
            return df
    return None


def _save_observed_cache(df: pd.DataFrame, name: str, as_of_year: int | None) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _observed_cache_path(name, as_of_year)
    df.to_parquet(path, index=False)
    logger.info("Cached observed_%s to %s (%d rows)", name, path, len(df))


# ---------------------------------------------------------------------------
# MLB-only stat extraction
# ---------------------------------------------------------------------------

def compute_observed_mlb_batting(
    session,
    as_of_year: int | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Per-player MLB-only career rate stats for hitters.

    Mirrors ``outcomes.compute_batting_war_proxy`` but adds the rate
    stats Tier 8 uses (wOBA, K%, ISO) on top of WAR / PA / peak_war.
    Filtered to ``Season.level == 'MLB'``; if ``as_of_year`` is given,
    seasons strictly after that year are excluded.

    Result is cached to ``data/cache/observed_batting_*.parquet`` keyed
    by DB-state hash + ``as_of_year``. Pass ``use_cache=False`` to
    force recomputation (used by refresh hooks).
    """
    if use_cache:
        cached = _load_observed_cache("batting", as_of_year)
        if cached is not None:
            return cached
    stmt = (
        select(
            Season.player_id, Season.year,
            BattingStats.pa, BattingStats.ab, BattingStats.hits,
            BattingStats.doubles, BattingStats.triples, BattingStats.home_runs,
            BattingStats.walks, BattingStats.strikeouts, BattingStats.hbp,
        )
        .join(Season.batting)
        .where(Season.level == "MLB")
    )
    if as_of_year is not None:
        stmt = stmt.where(Season.year <= as_of_year)
    rows = session.execute(stmt).all()
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "pa", "ab", "hits", "doubles", "triples",
        "home_runs", "walks", "strikeouts", "hbp",
    ])

    # We piggyback on outcomes.compute_batting_war_proxy for WAR (it
    # handles era-relative replacement runs and positional adj). Reuse
    # that result rather than re-implementing.
    from diamond_projections.outcomes import compute_batting_war_proxy
    war_df = compute_batting_war_proxy(session, through_year=as_of_year)
    if war_df.empty:
        return pd.DataFrame()

    def _row_woba(r):
        bl = BattingLine(
            pa=int(r.pa or 0), ab=int(r.ab or 0), hits=int(r.hits or 0),
            doubles=int(r.doubles or 0), triples=int(r.triples or 0),
            home_runs=int(r.home_runs or 0), walks=int(r.walks or 0),
            strikeouts=int(r.strikeouts or 0), hbp=int(r.hbp or 0),
        )
        w = calc_woba(bl)
        return float(w) if w is not None else np.nan

    df["woba"] = df.apply(_row_woba, axis=1)
    df["singles"] = df["hits"] - df["doubles"] - df["triples"] - df["home_runs"]
    df["tb"] = (df["singles"] + 2 * df["doubles"] + 3 * df["triples"]
                + 4 * df["home_runs"])
    # PA-weighted wOBA across multi-season careers — pre-multiply so the
    # groupby aggregation can use a plain sum.
    df["woba_pa"] = df["woba"].fillna(0.0) * df["pa"].fillna(0)

    grouped = df.groupby("player_id", as_index=False).agg(
        pa=("pa", "sum"),
        ab=("ab", "sum"),
        hits=("hits", "sum"),
        tb=("tb", "sum"),
        walks=("walks", "sum"),
        strikeouts=("strikeouts", "sum"),
        woba_num=("woba_pa", "sum"),
    )
    grouped["woba"] = grouped["woba_num"] / grouped["pa"].replace(0, np.nan)
    grouped["k_pct"] = grouped["strikeouts"] / grouped["pa"].replace(0, np.nan)
    grouped["iso"] = ((grouped["tb"] - grouped["hits"])
                      / grouped["ab"].replace(0, np.nan))

    out = grouped.merge(
        war_df[["player_id", "career_pa", "career_war", "peak_war"]],
        on="player_id", how="left",
    )
    out["mlb_pa"] = out["career_pa"].fillna(out["pa"]).astype(float)
    out["mlb_war"] = out["career_war"].fillna(0.0).astype(float)
    out["mlb_peak_war"] = out["peak_war"].fillna(0.0).astype(float)
    out["war_per_pa"] = out["mlb_war"] / out["mlb_pa"].replace(0, np.nan)
    out = out[["player_id", "mlb_pa", "mlb_war", "mlb_peak_war",
               "war_per_pa", "woba", "k_pct", "iso"]]
    if use_cache:
        _save_observed_cache(out, "batting", as_of_year)
    return out


def compute_observed_mlb_pitching(
    session,
    as_of_year: int | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Per-player MLB-only career rate stats for pitchers.

    Cached to ``data/cache/observed_pitching_*.parquet`` keyed by
    DB-state hash + ``as_of_year``.
    """
    if use_cache:
        cached = _load_observed_cache("pitching", as_of_year)
        if cached is not None:
            return cached
    stmt = (
        select(
            Season.player_id, Season.year,
            PitchingStats.ip, PitchingStats.hits_allowed,
            PitchingStats.earned_runs, PitchingStats.walks,
            PitchingStats.strikeouts, PitchingStats.home_runs_allowed,
        )
        .join(Season.pitching)
        .where(Season.level == "MLB")
    )
    if as_of_year is not None:
        stmt = stmt.where(Season.year <= as_of_year)
    rows = session.execute(stmt).all()
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "ip", "hits_allowed", "earned_runs",
        "walks", "strikeouts", "home_runs_allowed",
    ])

    from diamond_projections.outcomes import compute_pitching_war_proxy
    war_df = compute_pitching_war_proxy(session, through_year=as_of_year)
    if war_df.empty:
        return pd.DataFrame()

    def _row_fip(r):
        pl = PitchingLine(
            ip=float(r.ip or 0), hits_allowed=int(r.hits_allowed or 0),
            earned_runs=int(r.earned_runs or 0), walks=int(r.walks or 0),
            strikeouts=int(r.strikeouts or 0),
            home_runs_allowed=int(r.home_runs_allowed or 0),
        )
        f = calc_fip(pl, year=int(r.year))
        return float(f) if f is not None else np.nan

    df["fip"] = df.apply(_row_fip, axis=1)
    # IP-weighted FIP across multi-season careers.
    df["fip_ip"] = df["fip"].fillna(0.0) * df["ip"].fillna(0.0)
    # Approximate batters faced. Real BF column isn't ingested; use
    # IP*3 + walks + hits_allowed which is the FanGraphs convention.
    df["bf"] = (df["ip"] * 3 + df["walks"].fillna(0)
                + df["hits_allowed"].fillna(0))

    grouped = df.groupby("player_id", as_index=False).agg(
        ip=("ip", "sum"),
        bf=("bf", "sum"),
        walks=("walks", "sum"),
        strikeouts=("strikeouts", "sum"),
        fip_num=("fip_ip", "sum"),
    )
    grouped["fip"] = grouped["fip_num"] / grouped["ip"].replace(0, np.nan)
    grouped["k_pct"] = grouped["strikeouts"] / grouped["bf"].replace(0, np.nan)
    grouped["bb_pct"] = grouped["walks"] / grouped["bf"].replace(0, np.nan)

    out = grouped.merge(
        war_df[["player_id", "career_ip", "career_war", "peak_war"]],
        on="player_id", how="left",
    )
    out["mlb_ip"] = out["career_ip"].fillna(out["ip"]).astype(float)
    out["mlb_war"] = out["career_war"].fillna(0.0).astype(float)
    out["mlb_peak_war"] = out["peak_war"].fillna(0.0).astype(float)
    out["war_per_ip"] = out["mlb_war"] / out["mlb_ip"].replace(0, np.nan)
    out = out[["player_id", "mlb_ip", "mlb_war", "mlb_peak_war",
               "war_per_ip", "fip", "k_pct", "bb_pct"]]
    if use_cache:
        _save_observed_cache(out, "pitching", as_of_year)
    return out


# ---------------------------------------------------------------------------
# Per-tier Gaussian likelihood
# ---------------------------------------------------------------------------

@dataclass
class _TierGaussian:
    """Gaussian Naive-Bayes parameters for one (tier) under one player_type.

    Per-stat (mean, std). Missing stats are skipped at log-likelihood
    time (MCAR assumption — we only condition on what we observe).
    """
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    n: int = 0


@dataclass
class ObservedOutcomeLikelihood:
    """Per-tier likelihood + Bayesian update.

    ``stat_keys`` is fixed at construction (hitter vs pitcher panel).
    ``tier_params`` maps tier name → ``_TierGaussian``. Tiers without
    enough fit samples are absent; their likelihood term is implicitly
    1.0 (no information).
    """
    player_type: str
    stat_keys: tuple[str, ...]
    tier_params: dict[str, _TierGaussian] = field(default_factory=dict)
    n_fit: int = 0
    fit_as_of_year: int | None = None

    def fit(
        self,
        stats_df: pd.DataFrame,
        outcomes_df: pd.DataFrame,
        as_of_year: int,
        maturity_years: int = MATURITY_YEARS,
    ) -> "ObservedOutcomeLikelihood":
        """Fit per-tier Gaussians on mature historical MLBers.

        ``stats_df`` is the output of ``compute_observed_mlb_*`` filtered
        to ``as_of_year``. ``outcomes_df`` should carry ``first_mlb_year``
        and the WAR / PA / IP columns needed to assign tiers.

        We assign the tier per-player using ``tier_from_outcome`` based
        on the player's career and peak WAR. Players whose MLB career
        is too immature (first_mlb_year > as_of_year - maturity_years)
        are excluded — their tier label is still shifting.
        """
        if stats_df.empty:
            raise ValueError("empty stats_df — cannot fit likelihood")

        df = stats_df.copy()
        if "first_mlb_year" in outcomes_df.columns:
            df = df.merge(
                outcomes_df[["player_id", "first_mlb_year"]],
                on="player_id", how="left",
            )
            mature_cutoff = as_of_year - maturity_years
            df = df[df["first_mlb_year"].fillna(as_of_year + 1)
                    <= mature_cutoff].copy()

        # Two-way exclusion. We only have one side's stats here, but the
        # caller can pre-filter using two_way_player_ids. If not, skip.
        # (See ``fit_observed_outcome_models`` below for the wired path.)

        # Assign tier per row
        if self.player_type == "hitter":
            volume_col = "mlb_pa"
            mlber_thr = _HARD_FLOOR_HITTER_PA
        else:
            volume_col = "mlb_ip"
            mlber_thr = _HARD_FLOOR_PITCHER_IP

        def _row_tier(r) -> str:
            vol = float(r.get(volume_col, 0) or 0)
            war = float(r.get("mlb_war", 0) or 0)
            peak = float(r.get("mlb_peak_war", 0) or 0)
            is_mlber = (vol >= mlber_thr) and (war >= _HARD_FLOOR_WAR)
            return tier_from_outcome(
                is_mlber=is_mlber, career_war=war,
                peak_season_war=peak, player_type=self.player_type,
                position_group=r.get("position_group"),
            )

        df["tier"] = df.apply(_row_tier, axis=1)

        # Drop rows with no MLB volume — Bust tier here would be polluted
        # by zero-volume players whose stats are all NaN. The fit pool is
        # "mature MLBers" anyway.
        df = df[df[volume_col].fillna(0) > 0].copy()
        if df.empty:
            raise ValueError("no rows with MLB volume after filters")

        self.tier_params = {}
        for tier in TIERS:
            sub = df[df["tier"] == tier]
            # For the Bust tier, raise the volume floor so the Gaussian
            # doesn't catch cup-of-coffee outliers (see _BUST_FIT_MIN_*).
            if tier == "Bust":
                if self.player_type == "hitter":
                    sub = sub[sub[volume_col] >= _BUST_FIT_MIN_PA]
                else:
                    sub = sub[sub[volume_col] >= _BUST_FIT_MIN_IP]
            if len(sub) < _MIN_TIER_FIT_SAMPLES:
                logger.info(
                    "Tier %s has only %d %s samples — skipping (need %d)",
                    tier, len(sub), self.player_type, _MIN_TIER_FIT_SAMPLES,
                )
                continue
            params = _TierGaussian(n=len(sub))
            for stat in self.stat_keys:
                if stat not in sub.columns:
                    continue
                vals = sub[stat].dropna().values.astype(float)
                if len(vals) < _MIN_TIER_FIT_SAMPLES:
                    continue
                mean = float(np.mean(vals))
                std = float(np.std(vals, ddof=1))
                params.means[stat] = mean
                params.stds[stat] = max(std, _STD_FLOOR)
            self.tier_params[tier] = params

        self.n_fit = int(len(df))
        self.fit_as_of_year = int(as_of_year)
        logger.info(
            "Fit %s observed-outcome likelihood: %d players, "
            "tiers=%s, as_of=%d",
            self.player_type, self.n_fit,
            {t: p.n for t, p in self.tier_params.items()},
            as_of_year,
        )
        return self

    def log_likelihood(self, stats: dict, tier: str) -> float | None:
        """log p(stats | tier). Returns None if tier wasn't fit."""
        params = self.tier_params.get(tier)
        if params is None:
            return None
        ll = 0.0
        for stat, mean in params.means.items():
            v = stats.get(stat)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            std = params.stds[stat]
            ll += -0.5 * ((float(v) - mean) / std) ** 2
            ll += -0.5 * math.log(2 * math.pi * std * std)
        return ll

    def posterior(
        self,
        prior_tier_probs: dict[str, float],
        stats: dict,
        n: float,
        n0: float,
    ) -> dict[str, float]:
        """Bayesian update: posterior ∝ prior × likelihood^w.

        ``w = n / (n + n0)`` shrinks the likelihood update for small
        samples toward the prior. Tiers without a fitted likelihood
        (insufficient samples at fit time) keep their prior weight.
        Computed in log space for numerical stability.

        Defensive: NaN-in-prior, empty prior, or all-zero prior → return
        a copy of the prior unchanged. The caller's downstream tier
        normalization stays well-defined.
        """
        if n <= 0:
            return dict(prior_tier_probs)
        if not prior_tier_probs:
            return {}
        if any(
            isinstance(v, float) and math.isnan(v)
            for v in prior_tier_probs.values()
        ):
            return dict(prior_tier_probs)
        w = float(n) / (float(n) + float(n0))

        log_post: dict[str, float] = {}
        ll_by_tier: dict[str, float] = {}
        for tier in TIERS:
            ll = self.log_likelihood(stats, tier)
            if ll is not None:
                ll_by_tier[tier] = ll
        if not ll_by_tier:
            return dict(prior_tier_probs)
        # Re-center log-likelihoods so the largest is 0 — preserves the
        # ratios while avoiding underflow on softmax.
        max_ll = max(ll_by_tier.values())
        for tier in TIERS:
            prior = prior_tier_probs.get(tier, 0.0) or 0.0
            if prior <= 0:
                # Zero-prior tiers stay at zero (the update can't create
                # mass that wasn't already there).
                log_post[tier] = -math.inf
                continue
            ll = ll_by_tier.get(tier)
            if ll is None:
                # Tier without a fitted likelihood: keep the prior unchanged.
                log_post[tier] = math.log(prior)
            else:
                log_post[tier] = math.log(prior) + w * (ll - max_ll)

        finite_logs = [v for v in log_post.values() if v > -math.inf]
        if not finite_logs:
            return dict(prior_tier_probs)
        max_log = max(finite_logs)
        unnormalized = {t: math.exp(v - max_log) for t, v in log_post.items()}
        s = sum(unnormalized.values())
        if not (s > 0 and math.isfinite(s)):
            return dict(prior_tier_probs)
        return {t: v / s for t, v in unnormalized.items()}

    def update_with_hard_floor(
        self,
        prior_tier_probs: dict[str, float],
        stats: dict,
        n0: float | None = None,
    ) -> dict[str, float]:
        """Apply the full Tier 8 update: Bayesian + hard floor.

        Returns the prior unchanged if the player has no MLB volume
        (gate per CLAUDE.md). Otherwise:

        1. If volume is below the soft-update gate (400 PA / 50 IP),
           skip the Bayesian update — small-sample rate stats are too
           noisy to outperform the raw prior. Set ``DIAMOND_TIER8_SOFT=0``
           to disable the soft update entirely.
        2. Otherwise apply the posterior.
        3. Hard floor: if ≥500 PA / 200 IP AND ≥2 WAR, zero ``Bust``
           and renormalize the four MLBer tiers.

        ``stats`` must contain ``mlb_pa`` / ``mlb_war`` for hitters and
        ``mlb_ip`` / ``mlb_war`` for pitchers.
        """
        if self.player_type == "hitter":
            n = float(stats.get("mlb_pa", 0) or 0)
            volume_thr = _HARD_FLOOR_HITTER_PA
            soft_gate = _SOFT_GATE_HITTER_PA
            n0_default = DEFAULT_N0_HITTER
        else:
            n = float(stats.get("mlb_ip", 0) or 0)
            volume_thr = _HARD_FLOOR_PITCHER_IP
            soft_gate = _SOFT_GATE_PITCHER_IP
            n0_default = DEFAULT_N0_PITCHER
        if n <= 0:
            return dict(prior_tier_probs)
        if n0 is None:
            n0 = n0_default

        soft_enabled = (
            os.environ.get("DIAMOND_TIER8_SOFT", "1").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        if soft_enabled and n >= soft_gate:
            post = self.posterior(prior_tier_probs, stats, n=n, n0=n0)
        else:
            post = dict(prior_tier_probs)

        war = float(stats.get("mlb_war", 0) or 0)
        if n >= volume_thr and war >= _HARD_FLOOR_WAR:
            mlber_mass = sum(v for t, v in post.items() if t != "Bust")
            if mlber_mass > 0:
                post = {t: (0.0 if t == "Bust" else v / mlber_mass)
                        for t, v in post.items()}
            else:
                # Pathological prior: 100% mass on Bust (or empty/NaN).
                # Floor still says "they ARE an MLBer" — fall back to a
                # uniform distribution over the four MLBer tiers since
                # we have no signal for which subtier.
                non_bust = [t for t in TIERS if t != "Bust"]
                w_each = 1.0 / len(non_bust) if non_bust else 0.0
                post = {t: (0.0 if t == "Bust" else w_each) for t in TIERS}
        return post


# ---------------------------------------------------------------------------
# End-to-end fit + persistence
# ---------------------------------------------------------------------------

def fit_observed_outcome_models(
    session,
    as_of_year: int | None = None,
    maturity_years: int = MATURITY_YEARS,
) -> dict[str, ObservedOutcomeLikelihood]:
    """Fit hitter and pitcher likelihoods on a single DB session.

    Two-way players are excluded from BOTH fits — they distort per-tier
    Gaussians on either side. Mirrors ``outcomes._is_two_way``.
    """
    bat = compute_observed_mlb_batting(session, as_of_year=as_of_year)
    pit = compute_observed_mlb_pitching(session, as_of_year=as_of_year)

    two_way_ids: set[int] = set()
    if not bat.empty and not pit.empty:
        joined = bat[["player_id", "mlb_pa"]].merge(
            pit[["player_id", "mlb_ip"]], on="player_id", how="inner",
        )
        two_way = joined[(joined["mlb_pa"] >= _TWO_WAY_MIN_PA)
                         & (joined["mlb_ip"] >= _TWO_WAY_MIN_IP)]
        two_way_ids = set(two_way["player_id"].astype(int).tolist())

    if two_way_ids:
        bat = bat[~bat["player_id"].isin(two_way_ids)].copy()
        pit = pit[~pit["player_id"].isin(two_way_ids)].copy()

    # ``first_mlb_year`` for the maturity buffer. Pulled from the WAR
    # proxy frames which both expose it.
    from diamond_projections.outcomes import (
        compute_batting_war_proxy, compute_pitching_war_proxy,
    )
    bat_war = compute_batting_war_proxy(session, through_year=as_of_year)
    pit_war = compute_pitching_war_proxy(session, through_year=as_of_year)

    if as_of_year is None:
        as_of_year = int(pd.Timestamp.now().year)

    out: dict[str, ObservedOutcomeLikelihood] = {}
    if not bat.empty and not bat_war.empty:
        out["hitter"] = ObservedOutcomeLikelihood(
            player_type="hitter", stat_keys=HITTER_STAT_KEYS,
        ).fit(
            stats_df=bat, outcomes_df=bat_war,
            as_of_year=as_of_year, maturity_years=maturity_years,
        )
    if not pit.empty and not pit_war.empty:
        out["pitcher"] = ObservedOutcomeLikelihood(
            player_type="pitcher", stat_keys=PITCHER_STAT_KEYS,
        ).fit(
            stats_df=pit, outcomes_df=pit_war,
            as_of_year=as_of_year, maturity_years=maturity_years,
        )
    return out


def save_likelihood(
    likelihood: ObservedOutcomeLikelihood,
    player_type: str,
) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{player_type}_observed_outcome.pkl"
    with open(path, "wb") as f:
        pickle.dump(likelihood, f)
    return path


def load_likelihood(player_type: str) -> ObservedOutcomeLikelihood | None:
    path = MODEL_DIR / f"{player_type}_observed_outcome.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Single-player observed-stat lookup (cached)
# ---------------------------------------------------------------------------

_OBSERVED_BAT_CACHE: pd.DataFrame | None = None
_OBSERVED_PIT_CACHE: pd.DataFrame | None = None


def _observed_bat_cache(session) -> pd.DataFrame:
    global _OBSERVED_BAT_CACHE
    if _OBSERVED_BAT_CACHE is None:
        _OBSERVED_BAT_CACHE = compute_observed_mlb_batting(session)
    return _OBSERVED_BAT_CACHE


def _observed_pit_cache(session) -> pd.DataFrame:
    global _OBSERVED_PIT_CACHE
    if _OBSERVED_PIT_CACHE is None:
        _OBSERVED_PIT_CACHE = compute_observed_mlb_pitching(session)
    return _OBSERVED_PIT_CACHE


def reset_observed_caches() -> None:
    """Drop the in-memory caches (call after refresh / ingest)."""
    global _OBSERVED_BAT_CACHE, _OBSERVED_PIT_CACHE
    _OBSERVED_BAT_CACHE = None
    _OBSERVED_PIT_CACHE = None


def get_observed_stats(
    session,
    player_id: int,
    player_type: str,
) -> dict | None:
    """One-row lookup of observed MLB stats for a single player.

    Returns None if the player has no MLB volume (the caller should
    skip the Bayesian update in that case). The DataFrame backing this
    is cached process-wide.
    """
    if player_type == "hitter":
        df = _observed_bat_cache(session)
    else:
        df = _observed_pit_cache(session)
    if df.empty:
        return None
    sub = df[df["player_id"] == player_id]
    if sub.empty:
        return None
    return {k: (None if pd.isna(v) else float(v))
            for k, v in sub.iloc[0].to_dict().items()
            if k != "player_id"}
