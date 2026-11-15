"""Unified trajectory layer (front-office rebuild, Phase 2).

Every ranked player gets the same output: ``n_draws`` joint sampled paths of
fWAR by future season, ``S[draw, k]`` for seasons ``first_season + k``
(k = 0 … HORIZON-1), plus a matching ``played[draw, k]`` indicator (1 = the
draw has an MLB line that season). Every band the API serves — RoC, next-3,
per-season, surplus — is a quantile of a functional of these same draws,
never a sum of quantiles.

Sources
-------
* **MLB model** (``mlb_model.MLBCompModel``): already emits joint paths.
  Query rows come from ``build_mlb_pool`` with the anchor-volume floor
  relaxed, so low-volume current players still get a row. If a player's
  latest MLB season is before ``data_through`` (missed 2026), the anchor is
  that earlier season and the first ``data_through - anchor`` path years
  are dropped (already in the past). Shortcut: that conditions on the
  anchor season only, not on the fact that he then missed a year.
* **Prospect model** (``prospect_war.ProspectWARModel``, stats only, no
  tiers and no scouting grades): the comp model's 100 nearest comps, each
  matched at a dev stage ``(player_id, dev_stage)``, weighted by
  similarity alone, plus a WAR regressor that sets the level. A comp's
  *path* is his actual fWAR in the seasons after the match, aligned by
  years since draft: comp season ``comp_draft + (first_season -
  prospect_draft) + k`` maps to projection season ``first_season + k``.
  (Aligning on the stage's ``year`` is wrong for ``Draft+5+``: that stage
  aggregates every season from draft+5 to the end of a comp's career, so
  its ``year`` is his last season.) See ``comp_draws`` for the censoring
  rules.
* **Blend**: a mixture. ``round(w * n_draws)`` draws come from the MLB model
  and the rest from the prospect model, where ``w = mlb_model_weight`` ramps
  with career MLB PA / IP (``ramp_weight``). A mixture keeps each source's
  joint structure; averaging paths would shrink the spread.

Corrections (``Corrections``) put both sources on the realized-fWAR scale
before the blend. Prospect draws are tilted so their 7-yr mean hits a
linear stack of the comps' own 7-yr mean and the WAR regressor;
MLB draws are rescaled season by season, with one curve per age bucket and
forward-season group. They come from the walk-forward scale
check in ``validate_trajectory`` and are documented in CLAUDE.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from diamond_projections.mlb_features import HORIZON, RETIRED_GAP

N_DRAWS = 1000
MAX_HOPS = 4

# Gray-zone ramp: mlb_model_weight = clip((vol - lo) / (hi - lo), 0, 1),
# vol = career MLB PA (hitters) / IP (pitchers). Chosen by the walk-forward
# ramp sweep in ``validate_trajectory`` (see CLAUDE.md for the numbers).
RAMP = {"hitter": (0.0, 600.0), "pitcher": (0.0, 150.0)}


# ---------------------------------------------------------------------------
# MLB history lookup
# ---------------------------------------------------------------------------

class FGHistory:
    """Per-side fWAR by (mlbam_id, season), visible through ``data_through``."""

    def __init__(self, bat: pd.DataFrame, pit: pd.DataFrame, data_through: int):
        self.data_through = int(data_through)
        self.side: dict[str, dict[int, dict[int, float]]] = {}
        for pt, df, vol in (("hitter", bat, "pa"), ("pitcher", pit, "ip")):
            d = df[(df["year"] <= data_through) & df["mlbam_id"].notna()]
            g = d.groupby(["mlbam_id", "year"])["war"].sum()
            out: dict[int, dict[int, float]] = {}
            for (mid, yr), war in g.items():
                out.setdefault(int(mid), {})[int(yr)] = float(war or 0.0)
            self.side[pt] = out

    def seasons(self, player_type: str, mlbam_id) -> dict[int, float]:
        if mlbam_id is None or pd.isna(mlbam_id):
            return {}
        return self.side[player_type].get(int(mlbam_id), {})

    def comp_path(self, player_type: str, mlbam_id, start_season: int,
                  horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray, int, bool]:
        """(war[H], played[H], n_observed_prefix, retired) for seasons
        ``start_season … start_season + H - 1``.

        Never-MLB comps are a known all-zero path (the prospect pool is
        matured by construction: drafted ≥8 years before ``data_through``
        in validation, ≥10 in production). A comp whose last MLB season is
        ``<= data_through - RETIRED_GAP`` is retired: his tail is a known 0.
        Otherwise seasons past ``data_through`` are NaN (censored).
        """
        hist = self.seasons(player_type, mlbam_id)
        war = np.zeros(horizon)
        played = np.zeros(horizon)
        if not hist:
            return war, played, horizon, True
        retired = max(hist) <= self.data_through - RETIRED_GAP
        n_obs = horizon
        for k in range(horizon):
            y = start_season + k
            if y > self.data_through and not retired:
                war[k:] = np.nan
                played[k:] = np.nan
                n_obs = k
                break
            if y in hist:
                war[k] = hist[y]
                played[k] = 1.0
        return war, played, n_obs, retired


# ---------------------------------------------------------------------------
# Sampling with survivor-conditioned hot-deck
# ---------------------------------------------------------------------------

def sample_paths(Y: np.ndarray, P: np.ndarray, n_obs: np.ndarray, w: np.ndarray,
                 n_draws: int, rng: np.random.Generator,
                 match_activity: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n_draws`` comp paths by weight ``w`` and complete censored tails.

    A draw censored at offset ``c`` borrows ``Y[j, c:]`` from a donor ``j``
    observed at ``c`` whose MLB activity over ``[c-2, c-1]`` matches the
    draw's own (``match_activity``): active comps continue like other active
    comps, comps out of MLB at the cut continue like other comps who were
    out of MLB then (mostly zeros). Up to ``MAX_HOPS`` hops; leftovers are 0.
    """
    H = Y.shape[1]
    w = np.asarray(w, float)
    w = w / w.sum()
    draws = rng.choice(len(w), size=n_draws, p=w)
    S = Y[draws].copy()
    PL = P[draws].copy()
    cut = n_obs[draws].astype(int).copy()
    donor_active = {}
    for _ in range(MAX_HOPS):
        todo = cut < H
        if not todo.any():
            break
        for c in np.unique(cut[todo]):
            rows = np.where(todo & (cut == c))[0]
            lo = max(c - 2, 0)
            if c not in donor_active:
                donor_active[c] = (np.nansum(P[:, lo:c], axis=1) > 0) if c > 0 \
                    else np.ones(len(w), dtype=bool)
            observed = n_obs > c
            if match_activity and c > 0:
                own_active = np.nansum(PL[rows, lo:c], axis=1) > 0
                groups = ((own_active, donor_active[c]), (~own_active, ~donor_active[c]))
            else:
                groups = ((np.ones(len(rows), dtype=bool), donor_active[c]),)
            for sel, dmask in groups:
                rr = rows[sel]
                if not len(rr):
                    continue
                elig = observed & dmask
                if not elig.any():
                    elig = observed
                if not elig.any():
                    S[rr, c:] = np.nan_to_num(S[rr, c:])
                    PL[rr, c:] = np.nan_to_num(PL[rr, c:])
                    cut[rr] = H
                    continue
                pe = w * elig
                pe = pe / pe.sum() if pe.sum() > 0 else elig / elig.sum()
                donors = rng.choice(len(w), size=len(rr), p=pe)
                S[rr, c:] = Y[donors, c:]
                PL[rr, c:] = P[donors, c:]
                seg = np.isfinite(Y[donors, c:]).cumprod(axis=1).sum(axis=1)
                cut[rr] = c + seg
    return np.nan_to_num(S), np.nan_to_num(PL)


# ---------------------------------------------------------------------------
# Prospect draws
# ---------------------------------------------------------------------------

@dataclass
class ProspectContext:
    """Everything ``comp_draws`` needs besides the comps themselves."""
    player_type: str
    hist: FGHistory
    pid_to_mlbam: dict
    pid_to_draft: dict                 # player_id -> effective_draft_year
    first_season: int


def comp_weights(comps: pd.DataFrame, similarity_power: float = 2.0) -> np.ndarray:
    """The comp model's own kernel, similarity^power, normalized."""
    sim = comps["similarity"].to_numpy(float) ** similarity_power
    return sim / sim.sum() if sim.sum() > 0 else np.full(len(sim), 1.0 / len(sim))


def comp_draws(comps: pd.DataFrame, row: pd.Series, ctx: ProspectContext,
               rng: np.random.Generator, n_draws: int = N_DRAWS
               ) -> tuple[np.ndarray, np.ndarray] | None:
    """Joint per-season fWAR draws for a prospect from his comps.

    Comps are drawn by ``comp_weights`` (no tier reweighting: tested
    2026-11-13, the tier mix squashed the top of the board; CLAUDE.md).
    Each comp's path is his realized fWAR (same side: batting for hitters,
    pitching for pitchers) in comp seasons ``comp_draft + offset + k`` with
    ``offset = first_season - prospect_draft`` (years since draft at the
    first projected season); censoring per ``FGHistory.comp_path``; tails
    completed by ``sample_paths``. The level is set afterwards by
    ``Corrections.apply_prospect``.
    """
    if comps is None or len(comps) == 0:
        return None
    p_draft = row.get("effective_draft_year")
    if p_draft is None or pd.isna(p_draft):
        p_draft = int(row["year"]) - int(row.get("years_since_draft") or 0)
    offset = ctx.first_season - int(p_draft)
    Y = np.zeros((len(comps), HORIZON))
    P = np.zeros((len(comps), HORIZON))
    nob = np.zeros(len(comps), dtype=int)
    for i, (pid, yr) in enumerate(zip(comps["player_id"], comps["year"])):
        c_draft = ctx.pid_to_draft.get(int(pid))
        if c_draft is None or pd.isna(c_draft):
            c_draft = int(yr) - (int(row["year"]) - int(p_draft))
        Y[i], P[i], nob[i], _ = ctx.hist.comp_path(
            ctx.player_type, ctx.pid_to_mlbam.get(int(pid)), int(c_draft) + offset)
    return sample_paths(Y, P, nob, comp_weights(comps), n_draws, rng)


# ---------------------------------------------------------------------------
# MLB draws
# ---------------------------------------------------------------------------

def mlb_draws(model, qrow: pd.Series, first_season: int, rng_seed: int,
              n_draws: int = N_DRAWS, corrections: "Corrections | None" = None):
    """(S, played, projection dict) aligned to ``first_season``."""
    out = model.project(qrow, n_samples=n_draws, seed=rng_seed, return_samples=True)
    if not out:
        return None
    S = out["samples"]
    PL = out["played_samples"]
    if corrections is not None:
        S, PL = corrections.apply_mlb(S, PL, qrow.get("age"),
                                      np.random.default_rng(rng_seed + 1))
    skip = int(first_season - int(qrow["anchor_year"]) - 1)
    S = S[:, skip:]
    PL = PL[:, skip:]
    if S.shape[1] < HORIZON:
        pad = HORIZON - S.shape[1]
        S = np.hstack([S, np.zeros((len(S), pad))])
        PL = np.hstack([PL, np.zeros((len(PL), pad))])
    return S, PL, out


# ---------------------------------------------------------------------------
# Routing, blend, corrections
# ---------------------------------------------------------------------------

def ramp_weight(player_type: str, mlb_vol: float, ramp: dict | None = None) -> float:
    lo, hi = (ramp or RAMP)[player_type]
    if hi <= lo:
        return float(mlb_vol > lo)
    return float(np.clip((float(mlb_vol or 0.0) - lo) / (hi - lo), 0.0, 1.0))


def blend_draws(prospect: tuple | None, mlb: tuple | None, w: float,
                rng: np.random.Generator, n_draws: int = N_DRAWS):
    """Mixture of the two sources' draws with MLB share ``w``."""
    if mlb is None or w <= 0:
        return prospect
    if prospect is None or w >= 1:
        return mlb
    n_m = int(round(w * n_draws))
    im = rng.choice(len(mlb[0]), size=n_m, replace=len(mlb[0]) < n_m)
    ip = rng.choice(len(prospect[0]), size=n_draws - n_m,
                    replace=len(prospect[0]) < n_draws - n_m)
    S = np.vstack([mlb[0][im], prospect[0][ip]])
    PL = np.vstack([mlb[1][im], prospect[1][ip]])
    return S, PL


def model_source(w: float) -> str:
    if w <= 0:
        return "prospect"
    if w >= 1:
        return "mlb"
    return "blend"


# ≤26 and 27-29 used to be separate buckets. Their curves were noise (on
# the 2012↔2016 cross-check neither beat the uncorrected model), and the
# split put a cliff at 27: the same raw projection of 30 → 35 at age 26
# but 24 at age 27. Pooled they validate the same and the cliff is gone.
# The 30+ buckets cut over-projection in both directions and stay.
MLB_AGE_BUCKETS = ((0, 29), (30, 33), (34, 99))
PROSPECT_TILT_WINDOW = 7
MLB_TILT_WINDOW = 10   # validation's long-horizon summary window (draw-sum column 1)
# MLB corrections are per forward season (1 = anchor + 1), one curve per
# group. A single tilt on the 10-yr sum (the 2026-11-12 design) also cut
# the first seasons, which were already unbiased: next-3 bias −0.29 hitters.
MLB_OFFSET_GROUPS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 7), (8, 10), (11, 20))
MLB_CORRECTION_METHOD = "per_season"
PROSPECT_CORRECTION_METHOD = "war_stack"
# The prospect tilt keeps >= 5% of draws' worth of effective sample (50 of
# 1,000). Without it, a prospect whose comps almost never reached MLB (all
# 7-yr sums ~0) got every draw on his one outlier comp (p10 = p90 = 19.3).
PROSPECT_MIN_ESS_SHARE = 0.05
# "Chance of a 2+ WAR career" (prospects): the old MLBer bar, read off the
# draws instead of a tier classifier, then calibrated (``p_war2`` curve).
P_WAR2_THRESHOLD = 2.0


def offset_group_index(k: int) -> int:
    """Group of forward season ``k`` (1-based); past the last group -> last."""
    for i, (lo, hi) in enumerate(MLB_OFFSET_GROUPS):
        if lo <= k <= hi:
            return i
    return len(MLB_OFFSET_GROUPS) - 1


def rescale_season(s: np.ndarray, played: np.ndarray, target: float) -> np.ndarray:
    """Move one season's draws so their mean is ``target``.

    Multiplicative when the mean and target are both clearly positive (it
    keeps the band's shape and every zero a zero); otherwise an additive
    shift on the draws where the player played.
    """
    s = np.asarray(s, float).copy()
    m = float(s.mean())
    if m > 0.05 and target >= 0:
        return s * (target / m)
    pm = np.asarray(played) > 0
    if pm.any():
        s[pm] += (target - m) * len(s) / pm.sum()
    return s


def age_bucket_index(age) -> int:
    a = 27 if age is None or pd.isna(age) else int(round(float(age)))
    for i, (lo, hi) in enumerate(MLB_AGE_BUCKETS):
        if lo <= a <= hi:
            return i
    return len(MLB_AGE_BUCKETS) - 1


def tilt_weights(v: np.ndarray, target: float, min_ess: float = 0.0) -> np.ndarray:
    """Exponential tilt: weights ∝ exp(λ·z(v)) with Σw·v = target.

    The target is clipped into the interior of [min v, max v], so every
    resampled draw is still one of the player's own comp paths. With
    ``min_ess`` > 0, λ is also capped so the effective sample size
    (1 / Σw²) stays at least ``min_ess``: a target beyond nearly all the
    draws then moves the mean as far as it can instead of collapsing every
    draw onto the single most extreme path.
    """
    v = np.asarray(v, float)
    n = len(v)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-9:
        return np.full(n, 1.0 / n)
    t = float(np.clip(target, lo + 0.01 * (hi - lo), hi - 0.01 * (hi - lo)))
    z = (v - v.mean()) / v.std()

    def weights(lam):
        e = lam * z
        w = np.exp(e - e.max())
        return w / w.sum()

    a, b = -40.0, 40.0
    lam = 0.0
    for _ in range(80):
        lam = 0.5 * (a + b)
        m = float((weights(lam) * v).sum())
        if abs(m - t) < 1e-4:
            break
        a, b = (lam, b) if m < t else (a, lam)
    w = weights(lam)
    if min_ess > 0 and 1.0 / (w ** 2).sum() < min_ess:
        a, b = 0.0, lam          # ESS shrinks as |λ| grows: largest |λ| with ESS >= min_ess
        for _ in range(60):
            mid = 0.5 * (a + b)
            if 1.0 / (weights(mid) ** 2).sum() >= min_ess:
                a = mid
            else:
                b = mid
        w = weights(a)
    return w


def _prob_curve(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """A probability curve's knots, pinned at (0, 0) and, if it stops short
    of 1, at (1, 1)."""
    xs, ys = np.r_[0.0, c["x"]], np.r_[0.0, c["y"]]
    if xs[-1] < 1.0:
        xs, ys = np.r_[xs, 1.0], np.r_[ys, max(1.0, float(ys[-1]))]
    return xs, ys


@dataclass
class Corrections:
    """Walk-forward scale corrections (fit by ``validate_trajectory``).

    Each is a monotone calibration curve ``g`` from a projected mean fWAR
    to the realized mean of players projected like him, so the correction
    depends on the projection level, not just a global factor.

    * ``prospect[pt]``: a linear stack ``{intercept, comp, gbm}`` for the
      realized ``PROSPECT_TILT_WINDOW``-season fWAR from the comps' own
      W-season mean and the WAR regressor's career prediction. The draws
      are exponentially tilted so their W-season mean hits it, then
      resampled (every draw stays a real comp path).
    * ``mlb[pt][age bucket][offset group]``: one curve per forward season
      group (age at the anchor season). Each season's draws are rescaled
      (``rescale_season``) so its mean hits ``g(projected mean that
      season)``. This keeps the near term unbiased while still pulling down
      the over-projected long tail.
    """
    prospect: dict = field(default_factory=dict)
    mlb: dict = field(default_factory=dict)
    player_type: str = "hitter"
    # ``p_war2[pt]``: isotonic curve from the raw share of draws with
    # >= P_WAR2_THRESHOLD career fWAR to the realized rate (prospects).
    p_war2: dict = field(default_factory=dict)
    # ``mlb_p_active[pt][age bucket][offset group]``: projected share of
    # draws that play that season -> realized share (MLB model ran ~5 pts
    # high by year 3). Applied by trimming played draws to zero WAR.
    mlb_p_active: dict = field(default_factory=dict)

    def mlb_p_active_targets(self, p: np.ndarray, age,
                             player_type: str | None = None) -> np.ndarray | None:
        c = self.mlb_p_active.get(player_type or self.player_type)
        if not c:
            return None
        cb = c[age_bucket_index(age)]
        out = []
        for k, v in enumerate(p):
            xs, ys = _prob_curve(cb[offset_group_index(k + 1)])
            out.append(float(np.clip(np.interp(v, xs, ys), 0.0, 1.0)))
        return np.array(out)

    def calibrate_p_war2(self, p: float, player_type: str | None = None) -> float:
        c = self.p_war2.get(player_type or self.player_type)
        if not c:
            return float(p)
        xs, ys = _prob_curve(c)
        return float(np.clip(np.interp(p, xs, ys), 0.0, 1.0))

    def mlb_season_targets(self, means: np.ndarray, age,
                           player_type: str | None = None) -> np.ndarray | None:
        """Corrected mean per forward season (``means[0]`` = anchor + 1)."""
        c = self.mlb.get(player_type or self.player_type)
        if not c:
            return None
        cb = c[age_bucket_index(age)]
        return np.array([calibration_curve(cb[offset_group_index(k + 1)]["x"],
                                           cb[offset_group_index(k + 1)]["y"], float(m))
                         for k, m in enumerate(means)])

    def apply_mlb(self, S: np.ndarray, PL: np.ndarray, age, rng: np.random.Generator | None = None,
                  player_type: str | None = None):
        """Correct anchor-aligned MLB draws (column 0 = anchor + 1) season
        by season.

        1. WAR targets come from the untrimmed per-season means (what the
           WAR curves were fit on).
        2. Where the projected share of played draws is above its calibrated
           rate, a random subset of played draws becomes a missed season
           (0 WAR, not played). It never adds playing time.
        3. Each season is rescaled to its WAR target (``rescale_season``).
        """
        targets = self.mlb_season_targets(S.mean(axis=0), age, player_type)
        if targets is None:
            return S, PL
        S, PL = S.copy(), PL.copy()
        pa = self.mlb_p_active_targets(PL.mean(axis=0), age, player_type)
        if pa is not None:
            rng = rng if rng is not None else np.random.default_rng(0)
            for k in range(S.shape[1]):
                on = np.flatnonzero(PL[:, k] > 0)
                n_off = int(round((PL[:, k].mean() - pa[k]) * len(PL)))
                if n_off > 0 and len(on):
                    off = rng.choice(on, size=min(n_off, len(on)), replace=False)
                    PL[off, k] = 0.0
                    S[off, k] = 0.0
        out = np.column_stack([rescale_season(S[:, k], PL[:, k], targets[k])
                               for k in range(S.shape[1])])
        return out, PL

    def prospect_target(self, comp_mean: float, gbm_career: float,
                        player_type: str | None = None) -> float | None:
        c = self.prospect.get(player_type or self.player_type)
        if not c:
            return None
        return c["intercept"] + c["comp"] * comp_mean + c["gbm"] * gbm_career

    def apply_prospect(self, S: np.ndarray, PL: np.ndarray, rng: np.random.Generator,
                       gbm_career: float, player_type: str | None = None):
        v = S[:, :PROSPECT_TILT_WINDOW].sum(axis=1)
        target = self.prospect_target(float(v.mean()), float(gbm_career), player_type)
        if target is None:
            return S, PL
        w = tilt_weights(v, target, min_ess=PROSPECT_MIN_ESS_SHARE * len(v))
        idx = rng.choice(len(S), size=len(S), p=w)
        return S[idx], PL[idx]

    def for_type(self, player_type: str) -> "Corrections":
        return Corrections(self.prospect, self.mlb, player_type, self.p_war2, self.mlb_p_active)

    def to_json(self) -> dict:
        def r(a):
            return [round(float(x), 4) for x in a]

        return {"prospect": {k: {"method": PROSPECT_CORRECTION_METHOD, "window": PROSPECT_TILT_WINDOW,
                                 **{f: round(float(v[f]), 5) for f in ("intercept", "comp", "gbm")}}
                             for k, v in self.prospect.items()},
                "mlb": {k: {"method": MLB_CORRECTION_METHOD,
                            "age_buckets": [list(b) for b in MLB_AGE_BUCKETS],
                            "offset_groups": [list(g) for g in MLB_OFFSET_GROUPS],
                            "curves": [[{"x": r(c["x"]), "y": r(c["y"])} for c in bucket]
                                       for bucket in v]}
                        for k, v in self.mlb.items()},
                "p_war2": {k: {"threshold": P_WAR2_THRESHOLD, "x": r(v["x"]), "y": r(v["y"])}
                           for k, v in self.p_war2.items()},
                "mlb_p_active": {k: {"age_buckets": [list(b) for b in MLB_AGE_BUCKETS],
                                     "offset_groups": [list(g) for g in MLB_OFFSET_GROUPS],
                                     "curves": [[{"x": r(c["x"]), "y": r(c["y"])} for c in bucket]
                                                for bucket in v]}
                                 for k, v in self.mlb_p_active.items()}}

    @classmethod
    def from_json(cls, d: dict | None) -> "Corrections":
        d = d or {}
        pros = {}
        for k, v in (d.get("prospect") or {}).items():
            if not v:
                continue
            if v.get("method") != PROSPECT_CORRECTION_METHOD:
                raise ValueError(f"prospect corrections fit with method {v.get('method', 'tier curve')!r}, "
                                 f"code expects {PROSPECT_CORRECTION_METHOD!r}; rerun validate-trajectory")
            pros[k] = {f: float(v[f]) for f in ("intercept", "comp", "gbm")}
        mlb = {}
        for k, v in (d.get("mlb") or {}).items():
            if not v:
                continue
            if [tuple(b) for b in v["age_buckets"]] != list(MLB_AGE_BUCKETS):
                raise ValueError(f"corrections fit for age buckets {v['age_buckets']}, "
                                 f"code expects {MLB_AGE_BUCKETS}; rerun validate-trajectory")
            if (v.get("method") != MLB_CORRECTION_METHOD
                    or [tuple(g) for g in v.get("offset_groups", [])] != list(MLB_OFFSET_GROUPS)):
                raise ValueError(f"corrections fit with MLB method {v.get('method', 'tilt')!r} "
                                 f"and offset groups {v.get('offset_groups')}, code expects "
                                 f"{MLB_CORRECTION_METHOD!r} / {MLB_OFFSET_GROUPS}; "
                                 "rerun validate-trajectory")
            mlb[k] = [[{"x": np.asarray(c["x"]), "y": np.asarray(c["y"])} for c in bucket]
                      for bucket in v["curves"]]
        p2 = {k: {"x": np.asarray(v["x"]), "y": np.asarray(v["y"])}
              for k, v in (d.get("p_war2") or {}).items() if v}
        pa = {}
        for k, v in (d.get("mlb_p_active") or {}).items():
            if not v:
                continue
            if ([tuple(b) for b in v["age_buckets"]] != list(MLB_AGE_BUCKETS)
                    or [tuple(g) for g in v["offset_groups"]] != list(MLB_OFFSET_GROUPS)):
                raise ValueError("mlb_p_active curves fit for a different bucket layout; "
                                 "rerun validate-trajectory")
            pa[k] = [[{"x": np.asarray(c["x"]), "y": np.asarray(c["y"])} for c in bucket]
                     for bucket in v["curves"]]
        return cls(pros, mlb, "hitter", p2, pa)


def calibration_curve(x, y, p: float) -> float:
    """Piecewise-linear monotone map. Below the first knot: proportional.
    Above the last knot: an additive shift ``y[-1] - x[-1]``. (A
    proportional tail fit on as-of 2016 over-shot the as-of 2019 top 1% of
    hitters by ~50%; the additive tail keeps the top-end lift bounded.)"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if p <= x[0]:
        return float(y[0] * p / x[0]) if x[0] > 0 and p > 0 else float(min(p, y[0]))
    if p >= x[-1]:
        return float(p + (y[-1] - x[-1]))
    return float(np.interp(p, x, y))


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def band(x: np.ndarray, nd: int = 1) -> dict:
    """p10/p50/p90 plus the mean. Rankings use the mean (expected value):
    for a bust-or-star prospect the median sits near the bust outcome."""
    x = np.asarray(x, float)
    p10, p50, p90 = np.quantile(x, [0.1, 0.5, 0.9])
    return {"p10": round(float(p10), nd), "p50": round(float(p50), nd),
            "p90": round(float(p90), nd), "mean": round(float(x.mean()), nd)}


def summarize(S: np.ndarray, PL: np.ndarray) -> dict:
    """RoC / next-3 bands (from summed draws) + per-season marginals."""
    roc = S.sum(axis=1)
    n3 = S[:, :3].sum(axis=1)
    return {
        "roc": band(roc), "war3": band(n3),
        "roc_mean": float(roc.mean()), "war3_mean": float(n3.mean()),
        "season_p10": np.quantile(S, 0.1, axis=0),
        "season_p50": np.quantile(S, 0.5, axis=0),
        "season_p90": np.quantile(S, 0.9, axis=0),
        "season_mean": S.mean(axis=0),
        "p_active": PL.mean(axis=0),
    }
