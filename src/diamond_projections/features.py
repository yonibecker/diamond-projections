"""Feature engineering for prospect projection (WTS-style comp-based engine).

Builds feature matrices for hitters and pitchers where each row is a
(player, dev_stage) pair. Stats are translated to MLB-equivalent scale
using per-(league, year) MiLBe factors and PA/IP-weighted across a
player's leagues within each season.

Development stages:
    Draft+0  (draft/signing year)
    Draft+1  (one year after)
    Draft+2
    Draft+3
    Draft+4
    Draft+5+
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from diamond_projections.config import CACHE_DIR
from diamond_projections.db import Session
from diamond_projections.metrics import BattingLine, PitchingLine, calc_babip, calc_fip, calc_woba
from diamond_projections.milbe import (
    LEVEL_ORDER,
    LEVEL_RANK,
    load_league_season_factors,
    load_league_season_fallback_flags,
    load_level_year_factors,
    get_factor_with_fallback,
    get_factor_with_level_fallback,
)
from diamond_projections.park_factors import park_factor
from diamond_projections.models import (
    BattingStats,
    LeagueSeasonFactor,
    MLBOutcome,
    PitchingStats,
    Player,
    PlayerInjury,
    ScoutingGrades,
    Season,
    StatcastBatting,
    StatcastPitching,
)

logger = logging.getLogger(__name__)

# Average age at each level — fallback defaults used when DB is unreachable
# or the derivation query returns empty. `_derive_age_by_level` recomputes
# these PA/IP-weighted at each feature build so we don't drift as the dataset
# grows. The hardcoded numbers are the 2026-04-22 snapshot for posterity.
AVG_AGE_AT_LEVEL_HITTER = {
    "College": 21.3,
    "Rookie":  19.5,
    "A":       21.9,
    "A+":      23.1,
    "AA":      24.7,
    "AAA":     28.1,
    "MLB":     29.2,
}
AVG_AGE_AT_LEVEL_PITCHER = {
    "College": 22.3,
    "Rookie":  20.0,
    "A":       22.3,
    "A+":      23.5,
    "AA":      24.8,
    "AAA":     27.9,
    "MLB":     29.2,
}
# Backward-compat alias
AVG_AGE_AT_LEVEL = AVG_AGE_AT_LEVEL_HITTER


def _derive_age_by_level(session, player_type: str) -> dict[str, float]:
    """Return volume-weighted mean age per level, from the full DB.

    Keeps the build honest as the dataset grows — no hardcoded constant
    ever silently drifts. Falls back to the module-level defaults if the
    query returns zero rows at a level (e.g. empty DB in a test).
    """
    from sqlalchemy import select
    if player_type == "hitter":
        rows = session.execute(
            select(Season.level, Season.age, BattingStats.pa)
            .join(Season.batting)
            .where(Season.age.is_not(None))
            .where(BattingStats.pa >= MIN_PA_SEASON)
        ).all()
        defaults = AVG_AGE_AT_LEVEL_HITTER
        vol_col = "pa"
    else:
        rows = session.execute(
            select(Season.level, Season.age, PitchingStats.ip)
            .join(Season.pitching)
            .where(Season.age.is_not(None))
            .where(PitchingStats.ip >= MIN_IP_SEASON)
        ).all()
        defaults = AVG_AGE_AT_LEVEL_PITCHER
        vol_col = "ip"
    if not rows:
        return dict(defaults)
    df = pd.DataFrame(rows, columns=["level", "age", vol_col])
    out: dict[str, float] = {}
    for lvl in LEVEL_ORDER:
        g = df[df["level"] == lvl]
        if g.empty or g[vol_col].sum() <= 0:
            out[lvl] = defaults.get(lvl, 22.0)
        else:
            out[lvl] = float((g["age"] * g[vol_col]).sum() / g[vol_col].sum())
    return out


def _derive_hitter_age_by_pos_level(
    session,
) -> dict[tuple[str, str], float]:
    """PA-weighted mean age per (position_group, level) for hitters.

    Step 2 of model overhaul — catchers age slower than corner OF at
    every level (Class A catcher is 22.5 vs corner OF 21.7); without
    this, age_vs_level confuses position-relative-aged catchers with
    overaged corner OF. Returns a sparse dict — cells with zero
    qualifying volume are absent and callers should fall back to
    ``_derive_age_by_level``.
    """
    from sqlalchemy import select
    rows = session.execute(
        select(Season.position, Season.level, Season.age, BattingStats.pa)
        .join(Season.batting)
        .where(Season.age.is_not(None))
        .where(Season.position.is_not(None))
        .where(BattingStats.pa >= MIN_PA_SEASON)
    ).all()
    if not rows:
        return {}
    df = pd.DataFrame(rows, columns=["position", "level", "age", "pa"])
    df["pos_group"] = df["position"].map(_position_group)
    out: dict[tuple[str, str], float] = {}
    for (group, lvl), g in df.groupby(["pos_group", "level"], dropna=False):
        if g["pa"].sum() > 0:
            out[(str(group), str(lvl))] = float(
                (g["age"] * g["pa"]).sum() / g["pa"].sum()
            )
    return out

def _fv_blend(fg_fv, pipeline_fv) -> float:
    """Mean of populated FV values across scouting houses.

    Returns NaN when neither source has a value. When only one is
    populated, returns that value; when both are populated, returns
    their arithmetic mean. The kNN uses this single column so the
    historical pool's 30% fg_fv coverage carries the signal — instead
    of two separate columns where pipeline_fv is 0% in pool and
    median-imputes uniformly, neutralizing its differentiation power.
    """
    fg_ok = pd.notna(fg_fv)
    pi_ok = pd.notna(pipeline_fv)
    if fg_ok and pi_ok:
        return (float(fg_fv) + float(pipeline_fv)) / 2.0
    if fg_ok:
        return float(fg_fv)
    if pi_ok:
        return float(pipeline_fv)
    return float("nan")


_ARM_INJURY_TAGS = frozenset({"tj", "shoulder", "elbow", "forearm"})

# Window for "recent" injury aggregates (in years). 2-year window
# captures TJ-recovery prospects (typically 14-18 month rehab) and
# excludes long-ago injuries that didn't impede development.
_RECENT_INJURY_WINDOW_YEARS = 2

_ZERO_INJURY = {
    "il_days_career": 0.0,
    "il_count_career": 0.0,
    "arm_injury_count": 0.0,
    "tj_history": 0.0,
    "recent_il_days": 0.0,
    "recent_arm_count": 0.0,
}


def _load_injury_aggregates(
    session, as_of_year: int | None = None,
) -> dict[int, list[tuple[int, dict[str, int | float]]]]:
    """Per-player sorted timeline of *per-year* injury increments.

    Returns ``{player_id: [(year, increments), ...]}`` where each
    ``increments`` is a dict of:
      - ``days``: IL days that year
      - ``count``: IL stints that year
      - ``arm``: arm-related stints that year
      - ``tj``: TJ events that year

    These are PER-YEAR additions (not cumulative). ``_injury_at_year``
    aggregates them on demand into both cumulative-career and
    recent-window views, so a single timeline backs both metrics.

    Pass ``as_of_year`` to clip the feed at a cutoff (walk-forward
    freezing).
    """
    from sqlalchemy import select as _select
    stmt = _select(
        PlayerInjury.player_id,
        PlayerInjury.year,
        PlayerInjury.injury_type,
        PlayerInjury.days_missed,
    ).where(PlayerInjury.year.is_not(None))
    if as_of_year is not None:
        stmt = stmt.where(PlayerInjury.year <= as_of_year)
    rows = session.execute(stmt).all()
    if not rows:
        return {}

    # Group rows by (player, year)
    by_pid_year: dict[tuple[int, int], dict[str, int | float]] = {}
    for pid, year, itype, days in rows:
        key = (int(pid), int(year))
        slot = by_pid_year.setdefault(key, {
            "days": 0.0, "count": 0, "arm": 0, "tj": 0,
        })
        slot["days"] += float(days or 0)
        slot["count"] += 1
        if itype:
            t = itype.lower()
            if t in _ARM_INJURY_TAGS:
                slot["arm"] += 1
            if t == "tj":
                slot["tj"] += 1

    # Per-player sorted timeline of per-year increments
    out: dict[int, list[tuple[int, dict[str, int | float]]]] = {}
    pid_years: dict[int, list[int]] = {}
    for (pid, year), _ in by_pid_year.items():
        pid_years.setdefault(pid, []).append(year)
    for pid, years in pid_years.items():
        years.sort()
        out[pid] = [(y, by_pid_year[(pid, y)]) for y in years]
    return out


def _injury_at_year(
    timelines: dict[int, list[tuple[int, dict[str, int | float]]]],
    pid: int, year: int,
) -> dict[str, float]:
    """Aggregate a player's injury timeline through ``year`` into
    cumulative-career and recent-window features.

    Returns zero-filled dict when the player has no injury history.
    Recent-window covers the last ``_RECENT_INJURY_WINDOW_YEARS``
    years (inclusive of ``year``).
    """
    timeline = timelines.get(pid)
    if not timeline:
        return dict(_ZERO_INJURY)
    cum_days = cum_count = cum_arm = cum_tj = 0
    recent_days = recent_arm = 0
    recent_cutoff = year - _RECENT_INJURY_WINDOW_YEARS
    for y, inc in timeline:
        if y > year:
            break
        cum_days += inc["days"]
        cum_count += inc["count"]
        cum_arm += inc["arm"]
        cum_tj += inc["tj"]
        if y >= recent_cutoff:
            recent_days += inc["days"]
            recent_arm += inc["arm"]
    return {
        "il_days_career": float(cum_days),
        "il_count_career": float(cum_count),
        "arm_injury_count": float(cum_arm),
        "tj_history": 1.0 if cum_tj > 0 else 0.0,
        "recent_il_days": float(recent_days),
        "recent_arm_count": float(recent_arm),
    }


# Minimum volume thresholds per dev stage (sum across all leagues in that stage)
MIN_PA_STAGE_HITTER = 50
MIN_IP_STAGE_PITCHER = 20.0

# Outcome columns attached to feature rows for convenience (used for tier
# labeling, walk-forward metrics, comp meta). These are NEVER to be included
# in a model's feature allowlist — doing so leaks the label. `features_only`
# strips them; `CompModel.fit` asserts no overlap with `feature_cols`.
OUTCOME_COLUMNS: frozenset[str] = frozenset({
    "is_mlber",
    "is_star",
    "career_war",
    "career_pa",
    "career_ip",
    "peak_season_war",
    "has_outcome",
})


def features_only(df: pd.DataFrame) -> pd.DataFrame:
    """Return `df` with outcome columns dropped.

    Use this any time a feature DataFrame is about to be fed into a model,
    scaled, imputed, or correlated — anywhere a future refactor could
    otherwise pick up a label column by accident.
    """
    cols_to_drop = [c for c in df.columns if c in OUTCOME_COLUMNS]
    return df.drop(columns=cols_to_drop) if cols_to_drop else df


def outcomes_only(df: pd.DataFrame) -> pd.DataFrame:
    """Return keys + outcome columns. Useful when joining predictions back
    against ground truth for evaluation."""
    keys = [c for c in ("player_id", "dev_stage") if c in df.columns]
    cols = keys + [c for c in df.columns if c in OUTCOME_COLUMNS]
    return df[cols].copy()

# Minimum per-season volume to include a stint in stat aggregation
MIN_PA_SEASON = 30
MIN_IP_SEASON = 10.0

# Dev stage buckets
DEV_STAGES = ["Draft+0", "Draft+1", "Draft+2", "Draft+3", "Draft+4", "Draft+5+"]
DEV_STAGE_ORDER = {s: i for i, s in enumerate(DEV_STAGES)}


def dev_stage(years_since_draft: int | float) -> str:
    """Map years-since-draft into a bucketed dev stage."""
    if pd.isna(years_since_draft):
        return "Draft+0"
    y = int(years_since_draft)
    if y <= 0:
        return "Draft+0"
    if y == 1:
        return "Draft+1"
    if y == 2:
        return "Draft+2"
    if y == 3:
        return "Draft+3"
    if y == 4:
        return "Draft+4"
    return "Draft+5+"


def _position_group(pos: str | None) -> str:
    if not pos:
        return "OF"
    pos = str(pos).upper()
    if pos in {"C", "CATCHER"}:
        return "C"
    if pos in {"SS", "2B", "SHORTSTOP", "SECOND BASEMAN"}:
        return "MI"
    if pos in {"1B", "3B", "FIRST BASEMAN", "THIRD BASEMAN", "DH", "DESIGNATED HITTER"}:
        return "CI"
    if pos in {"OF", "LF", "CF", "RF",
               "OUTFIELDER", "LEFT FIELDER", "CENTER FIELDER", "RIGHT FIELDER"}:
        return "OF"
    return "OF"


# Defensive position-quality scale (Step 4 — position-as-defense
# proxy). The premium defensive positions are C and SS at the top
# (positional value plus high defensive demands), CF next, then 2B
# and 3B, and finally the corner-OF and 1B/DH bottom. Used as a
# feature in comp distance to differentiate within position groups
# (e.g., SS-stickers vs MI-with-2B-only) and to capture the prospect's
# "defensive home" relative to their position group.
_POSITION_DEF_VALUE = {
    "C": 1.00, "CATCHER": 1.00,
    "SS": 0.95, "SHORTSTOP": 0.95,
    "CF": 0.80, "CENTER FIELDER": 0.80,
    "2B": 0.65, "SECOND BASEMAN": 0.65,
    "3B": 0.55, "THIRD BASEMAN": 0.55,
    "RF": 0.40, "RIGHT FIELDER": 0.40,
    "LF": 0.30, "LEFT FIELDER": 0.30,
    "OF": 0.50, "OUTFIELDER": 0.50,  # generic; pulled toward CF/RF/LF average
    "1B": 0.20, "FIRST BASEMAN": 0.20,
    "DH": 0.00, "DESIGNATED HITTER": 0.00,
    "P":  0.00,
}


def _position_def_value(pos: str | None) -> float:
    """Defensive value scalar for a position, 0.0-1.0. Used as a comp
    distance feature alongside the position_group flags."""
    if not pos:
        return 0.50
    return _POSITION_DEF_VALUE.get(str(pos).upper(), 0.50)


# ---------------------------------------------------------------------------
# Cache helpers (content-addressed — cache invalidates when upstream changes)
# ---------------------------------------------------------------------------
def _cache_version() -> str:
    # Defensive: if the DB is missing tables (truncated bootstrap, a
    # very-fresh container before the bootstrap completes, etc.), each
    # COUNT query raises an OperationalError that crashes the whole
    # page. Wrap each lookup so a missing table just falls back to 0
    # — the cache version is then "no upstream signal" which builds a
    # consistent default key. The downstream feature build will fail
    # loudly (with a clearer error) if the DB is actually empty.
    from sqlalchemy.exc import OperationalError

    def _scalar(q):
        try:
            return session.execute(q).scalar() or 0
        except OperationalError:
            return 0

    session = Session()
    try:
        n_factors = _scalar(
            select(func.count(LeagueSeasonFactor.id))
            .where(LeagueSeasonFactor.version == "v2")
        )
        n_outcomes = _scalar(select(func.count(MLBOutcome.id)))
        n_scouting = _scalar(select(func.count(ScoutingGrades.id)))
        n_sc_bat = _scalar(select(func.count(StatcastBatting.id)))
        n_sc_pit = _scalar(select(func.count(StatcastPitching.id)))
        n_inj = _scalar(select(func.count(PlayerInjury.id)))
        max_year = _scalar(select(func.max(Season.year)))
        n_bonus = _scalar(
            select(func.count(Player.id))
            .where(Player.draft_year >= 2005)
            .where(Player.signing_bonus > 0)
        )
    finally:
        session.close()
    # Code-version stamp — any change to model.py or features.py
    # invalidates the cache. This catches feature-set additions,
    # weight changes, asymm config edits, etc., that don't show up
    # in any DB-state count.
    import pathlib
    src_dir = pathlib.Path(__file__).parent
    code_mtime = max(
        (p.stat().st_mtime for p in src_dir.glob("*.py")),
        default=0.0,
    )
    code_key = f"{int(code_mtime)}"

    key = (
        f"v3_f{n_factors}_o{n_outcomes}_s{n_scouting}"
        f"_b{n_sc_bat}_p{n_sc_pit}_i{n_inj}_sb{n_bonus}_y{max_year}"
        f"_c{code_key}"
    )
    return hashlib.md5(key.encode()).hexdigest()[:8]


def _load_cache(name: str) -> pd.DataFrame | None:
    version = _cache_version()
    path = CACHE_DIR / f"{name}_{version}.parquet"
    if path.exists():
        logger.info("Loading cached %s from %s", name, path)
        return pd.read_parquet(path)
    # Bootstrap fallback: ``db_bootstrap`` downloads release-shipped
    # cache parquets as ``{name}_latest.parquet``. They reflect the
    # cache_version that was current at snapshot time. If the on-disk
    # DB matches that snapshot, the schemas line up and we can use
    # the file directly. Promote it to the version-named path so the
    # next call hits the fast path. If schemas drift, the caller's
    # downstream feature merge will fail loudly and we'll fall through
    # to building from scratch.
    latest = CACHE_DIR / f"{name}_latest.parquet"
    if latest.exists():
        logger.info("Loading bootstrap-shipped cache %s from %s",
                    name, latest)
        df = pd.read_parquet(latest)
        try:
            df.to_parquet(path, index=False)
        except OSError:
            pass  # cache dir read-only — still return df
        return df
    return None


def _save_cache(df: pd.DataFrame, name: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    version = _cache_version()
    path = CACHE_DIR / f"{name}_{version}.parquet"
    df.to_parquet(path, index=False)
    logger.info("Cached %s to %s (%d rows)", name, path, len(df))


def clear_feature_cache() -> None:
    if CACHE_DIR.exists():
        for f in CACHE_DIR.glob("*.parquet"):
            f.unlink()
        logger.info("Feature cache cleared")


# ---------------------------------------------------------------------------
# Per-season MiLBe: combine stints across leagues within a year
# ---------------------------------------------------------------------------
def _compute_player_year_milbe(
    df: pd.DataFrame,
    metric_col: str,
    volume_col: str,
    factor_lookup,
) -> pd.DataFrame:
    """For each row, apply per-(league, year) factor then aggregate to
    one row per (player, year) by volume-weighted mean of the metric.

    ``factor_lookup`` is called with ``(league, level, year)``; closures
    that don't need the level can ignore it.
    """
    df = df.copy()
    df["factor"] = df.apply(
        lambda r: factor_lookup(r["league"], r["level"], int(r["year"])),
        axis=1,
    )
    milbe_col = f"milbe_{metric_col}"
    df[milbe_col] = df[metric_col] * df["factor"]
    return df


def _weighted_mean(values, weights):
    mask = pd.notna(values) & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


# ---------------------------------------------------------------------------
# Hitter features
# ---------------------------------------------------------------------------
def build_hitter_features(
    batting_factors: dict[tuple[str, int], float] | None = None,
    batting_level_factors: dict[tuple[str, int], float] | None = None,
    use_cache: bool = False,
    force_rebuild: bool = False,
    persist_cache: bool = True,
    as_of_year: int | None = None,
) -> pd.DataFrame:
    """Build feature matrix for hitter prospects (WTS-style).

    Returns one row per (player, dev_stage) with MiLBe-translated stats.
    Set ``persist_cache=False`` when the caller is building a one-off
    feature set with non-canonical factors (e.g. walk-forward validation's
    as-of-year freeze) — otherwise the cache gets polluted with the
    non-canonical features and any subsequent ``use_cache=True`` consumer
    will silently read them.

    ``batting_level_factors`` is the (level, year) → factor fallback for
    NULL-league rows. Walk-forward validation should pass a freeze-aware
    dict via ``derive_level_year_factors_from_cell_stats`` so the level
    fallback respects the same as-of cutoff as ``batting_factors``.
    """
    if use_cache and not force_rebuild:
        cached = _load_cache("hitter_features")
        if cached is not None:
            return cached

    if batting_factors is None:
        batting_factors = load_league_season_factors().get("batting", {})
    batting_fallback_flags = load_league_season_fallback_flags().get("batting", {})
    if batting_level_factors is None:
        batting_level_factors = load_level_year_factors().get("batting", {})

    session = Session()
    try:
        age_by_level = _derive_age_by_level(session, "hitter")
        # Per-player injury timelines (cumulative through year). Loaded
        # once per build; lookup at feature-row time forward-fills via
        # bisect. Walk-forward freezing handled by ``as_of_year``.
        injury_timelines = _load_injury_aggregates(session, as_of_year=as_of_year)
        # Step 2: position-level aging curve. Sparse — fall back to
        # global level if a (pos, level) cell has no qualifying volume.
        age_by_pos_level = _derive_hitter_age_by_pos_level(session)
        stmt = (
            select(
                Season.player_id, Season.year, Season.league, Season.level,
                Season.team,
                Season.age, Season.position,
                Player.height_inches, Player.weight_lbs,
                Player.draft_year, Player.draft_round, Player.draft_pick,
                Player.signing_bonus, Player.bats, Player.primary_position,
                BattingStats.pa, BattingStats.ab, BattingStats.hits,
                BattingStats.doubles, BattingStats.triples,
                BattingStats.home_runs, BattingStats.walks,
                BattingStats.strikeouts, BattingStats.hbp,
                BattingStats.sb, BattingStats.cs,
                ScoutingGrades.fv,
                ScoutingGrades.pipeline_fv,
                ScoutingGrades.hit_future, ScoutingGrades.raw_future,
                ScoutingGrades.spd_future, ScoutingGrades.fld_future,
                ScoutingGrades.game_future,
            )
            .join(Season.batting)
            .join(Season.player)
            .outerjoin(ScoutingGrades, ScoutingGrades.player_id == Season.player_id)
            .where(BattingStats.pa >= MIN_PA_SEASON)
            .where(Season.level.is_not(None))
        )
        # Walk-forward freeze: build features against only seasons
        # ≤ as_of_year so per-player aggregations don't include
        # post-cutoff stats. Without this, a 2010-drafted player's
        # Draft+5+ row would aggregate 2015-2026 even when the
        # validation cutoff is 2015. Audit fix 2026-05-03.
        if as_of_year is not None:
            stmt = stmt.where(Season.year <= as_of_year)
        rows = session.execute(stmt).all()
    finally:
        session.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "league", "level", "team", "age", "position",
        "height_inches", "weight_lbs",
        "draft_year", "draft_round", "draft_pick", "signing_bonus",
        "bats", "primary_position",
        "pa", "ab", "hits", "doubles", "triples", "home_runs",
        "walks", "strikeouts", "hbp", "sb", "cs",
        "fg_fv", "pipeline_fv",
        "hit_future", "raw_future", "spd_future",
        "fld_future", "game_future",
    ])

    # Compute rate stats
    def _bl(r):
        return BattingLine(
            pa=int(r.pa), ab=int(r.ab), hits=int(r.hits),
            doubles=int(r.doubles), triples=int(r.triples),
            home_runs=int(r.home_runs), walks=int(r.walks),
            strikeouts=int(r.strikeouts), hbp=int(r.hbp or 0),
        )
    df["woba"] = df.apply(lambda r: calc_woba(_bl(r), year=int(r.year)), axis=1)
    # Park-neutralize wOBA before MiLBe translation (so Coors inflation /
    # Marlins deflation doesn't leak into translated numbers).
    df["park_factor"] = df["team"].apply(park_factor)
    df["woba_park_neutral"] = df["woba"] / df["park_factor"].where(df["park_factor"] > 0, 1.0)
    df["woba"] = df["woba_park_neutral"]
    df["babip"] = df.apply(lambda r: calc_babip(_bl(r)), axis=1)
    df["k_pct"] = df["strikeouts"] / df["pa"]
    df["bb_pct"] = df["walks"] / df["pa"]
    df["iso"] = (df["doubles"] + 2 * df["triples"] + 3 * df["home_runs"]) / \
                df["ab"].replace(0, np.nan)
    df["hr_rate"] = df["home_runs"] / df["pa"]
    # Speed proxy: steals per time on first (singles + walks + HBP).
    df["sb"] = df["sb"].fillna(0).astype(float)
    df["cs"] = df["cs"].fillna(0).astype(float)
    df["on_first"] = (df["hits"] - df["doubles"] - df["triples"] - df["home_runs"]
                      + df["walks"] + df["hbp"].fillna(0)).clip(lower=0).astype(float)

    # Apply per-(league, year) MiLBe factor (level-aggregated fallback
    # when league is NULL — typical of FanGraphs aggregate-only stints).
    def _factor_lookup(league, level, year):
        return get_factor_with_level_fallback(
            batting_factors, batting_level_factors, league, level, year,
        )
    df = _compute_player_year_milbe(df, "woba", "pa", _factor_lookup)

    # Age-vs-level — position-aware. Catchers age slower than corner OF
    # at every level, so a 22.5yo catcher at A+ is on time, while a
    # 22.5yo corner OF at the same level is overaged. With a single
    # global curve, both got the same age_vs_level value. (Step 2)
    pos_groups = df["position"].map(_position_group)
    pos_lvl_lookup = df.apply(
        lambda r: age_by_pos_level.get(
            (str(_position_group(r["position"])), str(r["level"])),
            age_by_level.get(r["level"], np.nan),
        ),
        axis=1,
    )
    df["age_vs_level"] = df["age"] - pos_lvl_lookup
    df["level_rank"] = df["level"].map(LEVEL_RANK)

    # Effective draft year (use first pro season as fallback for intl signings)
    first_pro_year = df.groupby("player_id")["year"].min().rename("first_pro_year")
    df = df.merge(first_pro_year, on="player_id", how="left")
    df["effective_draft_year"] = df["draft_year"].fillna(df["first_pro_year"])
    df["years_since_draft"] = df["year"] - df["effective_draft_year"]
    df["dev_stage"] = df["years_since_draft"].apply(dev_stage)

    # Phase C: signed_age = age at first pro season. Discriminates
    # international amateur signings (sign at 16, debut DSL at 17),
    # HS draftees (sign at 18), and college draftees (sign at 21-22).
    # Per-player constant — same value across every dev_stage row.
    first_pro_age = df.groupby("player_id").apply(
        lambda g: g.loc[g["year"].idxmin(), "age"], include_groups=False,
    ).rename("signed_age")
    df = df.merge(first_pro_age, on="player_id", how="left")

    # Load outcomes + Statcast batting
    session = Session()
    try:
        outcomes = {
            o.player_id: o
            for o in session.execute(
                select(MLBOutcome)
                .where(MLBOutcome.player_id.in_(df["player_id"].unique().tolist()))
            ).scalars().all()
        }
        # Statcast: one row per (player_id, year). We aggregate by
        # (player_id, dev_stage) along with the main stats.
        sc_rows = session.execute(
            select(
                StatcastBatting.player_id, StatcastBatting.year,
                StatcastBatting.avg_ev, StatcastBatting.max_ev,
                StatcastBatting.hard_hit_pct, StatcastBatting.barrel_pct,
                StatcastBatting.xwoba, StatcastBatting.sprint_speed,
            )
        ).all()
    finally:
        session.close()
    sc_df = pd.DataFrame(sc_rows, columns=[
        "player_id", "year", "avg_ev", "max_ev",
        "hard_hit_pct", "barrel_pct", "xwoba_savant", "sprint_speed",
    ])
    df = df.merge(sc_df, on=["player_id", "year"], how="left")

    # Aggregate per (player, dev_stage): combine across years AND leagues
    features = []
    for (pid, stage), g in df.groupby(["player_id", "dev_stage"]):
        total_pa = int(g["pa"].sum())
        if total_pa < MIN_PA_STAGE_HITTER:
            continue

        pa = g["pa"].astype(float)
        milbe_woba = _weighted_mean(g["milbe_woba"], pa)
        # Statcast — PA-weighted where present, NaN if never recorded.
        sc_avg_ev = _weighted_mean(g["avg_ev"], pa)
        sc_max_ev = _weighted_mean(g["max_ev"], pa)
        sc_hard_hit = _weighted_mean(g["hard_hit_pct"], pa)
        sc_barrel = _weighted_mean(g["barrel_pct"], pa)
        sc_xwoba = _weighted_mean(g["xwoba_savant"], pa)
        sc_sprint = _weighted_mean(g["sprint_speed"], pa)
        woba = _weighted_mean(g["woba"], pa)
        k_pct = _weighted_mean(g["k_pct"], pa)
        bb_pct = _weighted_mean(g["bb_pct"], pa)
        iso = _weighted_mean(g["iso"], pa)
        babip = _weighted_mean(g["babip"], pa)
        hr_rate = _weighted_mean(g["hr_rate"], pa)
        on1 = float(g["on_first"].sum()) if "on_first" in g else 0.0
        att = float((g["sb"] + g["cs"]).sum()) if "sb" in g else 0.0
        sb_rate = float(g["sb"].sum()) / on1 if on1 > 0 else np.nan
        sb_success = float(g["sb"].sum()) / att if att >= 5 else np.nan

        # Highest level reached in this stage
        top = g.loc[g["level_rank"].idxmax()]
        age_vs_level = float(top["age_vs_level"]) if pd.notna(top["age_vs_level"]) else np.nan

        outcome = outcomes.get(pid)

        pos_group = _position_group(top.get("position") or top.get("primary_position"))

        # Defensive-position signals (Step 4). Compute over all stints
        # in this dev_stage row (not just the highest-level top row),
        # PA-weighted across positions.
        stage_pos_pa: dict[str, float] = {}
        for _, sr in g.iterrows():
            sp = sr.get("position")
            if sp is None or (isinstance(sp, float) and pd.isna(sp)):
                continue
            stage_pos_pa[str(sp).upper()] = (
                stage_pos_pa.get(str(sp).upper(), 0.0) + float(sr["pa"])
            )
        if stage_pos_pa:
            modal_pos = max(stage_pos_pa, key=stage_pos_pa.get)
            stage_pa_total = sum(stage_pos_pa.values())
            position_stickiness = (
                float(stage_pos_pa[modal_pos] / stage_pa_total)
                if stage_pa_total > 0 else 0.0
            )
            # PA-weighted average defensive value across all positions
            # the prospect played this stage.
            def_value = (
                sum(_position_def_value(p) * pa for p, pa in stage_pos_pa.items())
                / stage_pa_total
            )
        else:
            modal_pos = None
            position_stickiness = float("nan")
            def_value = float("nan")

        features.append({
            "player_id": int(pid),
            "dev_stage": stage,
            "dev_stage_rank": DEV_STAGE_ORDER.get(stage, 0),
            "year": int(g["year"].max()),
            "draft_year": top.get("draft_year"),
            "effective_draft_year": int(top["effective_draft_year"]),
            "years_since_draft": int(g["years_since_draft"].max()),
            "is_international": float(pd.isna(top.get("draft_year"))),
            "signed_age": (float(top["signed_age"])
                           if pd.notna(top.get("signed_age")) else np.nan),

            # MiLBe-translated production (volume-weighted across leagues)
            "milbe_woba": milbe_woba,
            # Age-adjusted milbe_wOBA — adds a "developmental premium"
            # for being young-for-level. A 19yo at AA who reaches that
            # level has cleared a much higher selection bar than a 24yo
            # at AA, so even modest production at young ages is much
            # more predictive of future MLB outcome than the raw wOBA
            # suggests.
            #
            # The 0.018 coefficient is calibrated (2026-05-07): linear
            # regression of career_WAR ~ milbe_woba + age_premium +
            # interaction on the 1995-2010 historical hitter pool gave
            # an empirical optimum of 0.024, but at 0.024 walk-forward
            # showed +0.006 P(MLBer) AUC and -0.009 P(Star) AUC — the
            # empirical fit overshoots on P(Star) probably because
            # historical young-for-level prospects skew toward
            # All-Star/Starter outcomes (volume-only Star threshold
            # 20 WAR is a high bar relative to "MLBer reaches"). 0.018
            # is the midpoint between original 0.012 and empirical
            # 0.024; trades a bit of P(MLBer) lift for keeping P(Star)
            # roughly flat. Only lifts; older-than-typical prospects
            # are unaffected.
            "age_adjusted_milbe_woba": (
                milbe_woba + 0.018 * max(0.0, -age_vs_level)
                if pd.notna(milbe_woba) and pd.notna(age_vs_level)
                else milbe_woba
            ),
            "raw_woba": woba,
            "k_pct": k_pct,
            "bb_pct": bb_pct,
            "k_minus_bb_pct": (k_pct - bb_pct) if pd.notna(k_pct) and pd.notna(bb_pct) else np.nan,
            "iso": iso,
            "babip": babip,
            "hr_rate": hr_rate,
            "sb_rate": sb_rate,
            "sb_success": sb_success,
            "total_pa": total_pa,
            # log1p(PA) used as a comp-distance feature with heavy
            # weight at Draft+0/+1 (see STAGE_WEIGHT_MULTIPLIERS in
            # model.py). Goal: thin-sample early-stage prospects
            # k-NN to other thin-sample comps rather than to
            # mature-sample comps that happened to have similar
            # rate stats. Step 1d of model overhaul.
            "sample_pa_log": float(np.log1p(total_pa)),

            # Level reached
            "highest_level": top["level"],
            "highest_level_rank": int(top["level_rank"]),
            "primary_league": top["league"],
            "age_vs_level": age_vs_level,
            # True iff the primary-league MiLBe factor came from a
            # fallback (insufficient cross-level transitions, or a
            # NULL-league stint that only has level-aggregated context).
            # Cards built on these rows should be tagged low-confidence.
            "milbe_factor_is_fallback": (
                pd.isna(top["league"]) or top["league"] is None
                or bool(batting_fallback_flags.get(
                    (str(top["league"]), int(top["year"])), False
                ))
            ),

            # Bio
            "height_inches": top.get("height_inches"),
            "weight_lbs": top.get("weight_lbs"),
            "bats": top.get("bats"),
            "position": top.get("position") or top.get("primary_position"),
            "position_group": pos_group,
            "is_catcher": float(pos_group == "C"),
            "is_middle_if": float(pos_group == "MI"),
            "is_corner": float(pos_group == "CI"),
            "is_outfielder": float(pos_group == "OF"),
            # Step 4 defensive proxies. ``pos_def_value`` separates SS
            # from 2B (within MI), CF from corner OF (within OF), etc.
            # ``position_stickiness`` measures defensive certainty —
            # players who hold one position over a stage (1.0) are
            # locked in vs ones being shuffled (0.4).
            "pos_def_value": def_value,
            "position_stickiness": position_stickiness,

            # Injury history (cumulative through this dev_stage's
            # year). Sourced from MLB StatsAPI transactions back to
            # 2010. Hitter relevance: total IL exposure correlates
            # with downside risk (chronic injury proneness vs healthy
            # career). Limited signal pre-2010 — that cohort gets
            # zero-filled.
            **{
                f"injury_{k}": v for k, v in
                _injury_at_year(injury_timelines, int(pid),
                                int(g["year"].max())).items()
            },

            # Draft / signing
            "draft_round": top.get("draft_round"),
            "draft_pick_log": (np.log1p(top["draft_pick"])
                               if pd.notna(top.get("draft_pick")) else np.nan),
            "signing_bonus_log": (np.log1p(top["signing_bonus"])
                                  if pd.notna(top.get("signing_bonus")) else np.nan),

            # Scouting grades (nullable). ``fg_fv`` and ``pipeline_fv``
            # are the two scouting houses' Overall grades; ``fv_blend``
            # is the mean of populated values (or whichever single
            # source has data) and is what the kNN actually uses. The
            # blend has fg_fv's 30% historical pool coverage, while
            # current-prospect projections benefit from Pipeline's
            # additional input where it disagrees with FG.
            "fg_fv": top.get("fg_fv") if pd.notna(top.get("fg_fv")) else np.nan,
            "pipeline_fv": top.get("pipeline_fv") if pd.notna(top.get("pipeline_fv")) else np.nan,
            "fv_blend": _fv_blend(top.get("fg_fv"), top.get("pipeline_fv")),
            "hit_future": top.get("hit_future") if pd.notna(top.get("hit_future")) else np.nan,
            "raw_future": top.get("raw_future") if pd.notna(top.get("raw_future")) else np.nan,
            "spd_future": top.get("spd_future") if pd.notna(top.get("spd_future")) else np.nan,
            "fld_future": top.get("fld_future") if pd.notna(top.get("fld_future")) else np.nan,
            "game_future": top.get("game_future") if pd.notna(top.get("game_future")) else np.nan,

            # Outcomes (nullable for current prospects)
            "is_mlber": bool(outcome.is_mlber) if outcome else False,
            "is_star": bool(outcome.is_star) if outcome else False,
            "career_war": float(outcome.career_war or 0.0) if outcome else 0.0,
            "career_pa": int(outcome.career_pa or 0) if outcome else 0,
            "peak_season_war": float(outcome.peak_season_war or 0.0) if outcome else 0.0,
            "has_outcome": outcome is not None,

            # Statcast (only populated for AAA/MLB seasons ≥ 2015)
            "sc_avg_ev": sc_avg_ev,
            "sc_max_ev": sc_max_ev,
            "sc_hard_hit_pct": sc_hard_hit,
            "sc_barrel_pct": sc_barrel,
            "sc_xwoba": sc_xwoba,
            "sc_sprint_speed": sc_sprint,
        })

    result = pd.DataFrame(features)
    result = _attach_trajectory_features(
        result, metric_cols=["milbe_woba", "k_pct", "bb_pct"],
    )
    n_fallback = int(result["milbe_factor_is_fallback"].sum()) if "milbe_factor_is_fallback" in result.columns else 0
    logger.info(
        "Built %d hitter feature rows (%d players, %d MLBers, %d Stars, "
        "%d on fallback factors)",
        len(result), result["player_id"].nunique(),
        int(result["is_mlber"].sum()), int(result["is_star"].sum()),
        n_fallback,
    )
    if persist_cache:
        _save_cache(result, "hitter_features")
    return result


def _attach_trajectory_features(
    df: pd.DataFrame,
    metric_cols: list[str],
) -> pd.DataFrame:
    """Add *_delta columns — change in each metric vs the player's
    immediately preceding dev_stage row.

    Each row is (player, dev_stage). Dev stages have a rank order
    (Draft+0 < Draft+1 < ... < Draft+5+). For every metric in
    ``metric_cols`` we shift by one rank-ordered row per player, so the
    earliest-stage row gets NaN and subsequent rows get `current - prior`.
    The comp-distance machinery already median-imputes NaN per stage, so
    Draft+0 rows don't break.

    Stage-gap handling (audit fix 2026-05-03): if a player skipped a
    stage (e.g. Draft+0 → Draft+2 because Draft+1 didn't clear the
    volume floor), the naive shift would label Draft+2 − Draft+0 as
    a single-stage delta, contaminating the trajectory feature. We
    null those rows out so the comp model treats them as missing
    rather than mis-labeled.
    """
    if df.empty:
        return df
    df = df.sort_values(["player_id", "dev_stage_rank"]).copy()
    prior_rank = df.groupby("player_id")["dev_stage_rank"].shift(1)
    rank_gap = df["dev_stage_rank"] - prior_rank
    adjacent_mask = rank_gap == 1
    for col in metric_cols:
        if col not in df.columns:
            continue
        prior = df.groupby("player_id")[col].shift(1)
        delta = df[col] - prior
        # Only keep deltas where the prior row was the immediately
        # preceding dev_stage; non-adjacent gaps → NaN (median-imputed
        # at fit time, same as Draft+0 rows).
        df[f"{col}_delta"] = delta.where(adjacent_mask)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pitcher features
# ---------------------------------------------------------------------------
def build_pitcher_features(
    pitching_factors: dict[tuple[str, int], float] | None = None,
    pitching_level_factors: dict[tuple[str, int], float] | None = None,
    pitching_kbb_level_factors: dict[tuple[str, int], float] | None = None,
    use_cache: bool = False,
    force_rebuild: bool = False,
    persist_cache: bool = True,
    as_of_year: int | None = None,
) -> pd.DataFrame:
    """Build feature matrix for pitcher prospects (WTS-style).

    See ``build_hitter_features`` for ``persist_cache`` semantics. The
    two ``*_level_factors`` overrides exist for walk-forward validation;
    leave None for normal use.
    """
    if use_cache and not force_rebuild:
        cached = _load_cache("pitcher_features")
        if cached is not None:
            return cached

    if pitching_factors is None:
        pitching_factors = load_league_season_factors().get("pitching", {})
    pitching_fallback_flags = load_league_season_fallback_flags().get("pitching", {})
    if pitching_level_factors is None:
        pitching_level_factors = load_level_year_factors().get("pitching", {})
    if pitching_kbb_level_factors is None:
        pitching_kbb_level_factors = load_level_year_factors().get("pitching_kbb", {})

    session = Session()
    try:
        age_by_level = _derive_age_by_level(session, "pitcher")
        injury_timelines = _load_injury_aggregates(session, as_of_year=as_of_year)
        stmt = (
            select(
                Season.player_id, Season.year, Season.league, Season.level,
                Season.team,
                Season.age, Season.position,
                Player.height_inches, Player.weight_lbs, Player.throws,
                Player.draft_year, Player.draft_round, Player.draft_pick,
                Player.signing_bonus, Player.primary_position,
                PitchingStats.ip, PitchingStats.hits_allowed,
                PitchingStats.earned_runs, PitchingStats.walks,
                PitchingStats.strikeouts, PitchingStats.home_runs_allowed,
                PitchingStats.games_started, PitchingStats.games_pitched,
                ScoutingGrades.fv,
                ScoutingGrades.pipeline_fv,
                ScoutingGrades.fb_grade, ScoutingGrades.cb_grade,
                ScoutingGrades.sl_grade, ScoutingGrades.ch_grade,
                ScoutingGrades.cmd_grade,
            )
            .join(Season.pitching)
            .join(Season.player)
            .outerjoin(ScoutingGrades, ScoutingGrades.player_id == Season.player_id)
            .where(PitchingStats.ip >= MIN_IP_SEASON)
            .where(Season.level.is_not(None))
        )
        # See build_hitter_features comment for the as_of_year guard.
        if as_of_year is not None:
            stmt = stmt.where(Season.year <= as_of_year)
        rows = session.execute(stmt).all()
    finally:
        session.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=[
        "player_id", "year", "league", "level", "team", "age", "position",
        "height_inches", "weight_lbs", "throws",
        "draft_year", "draft_round", "draft_pick", "signing_bonus",
        "primary_position",
        "ip", "hits_allowed", "earned_runs", "walks", "strikeouts",
        "home_runs_allowed", "games_started", "games_pitched",
        "fg_fv", "pipeline_fv",
        "fb_grade", "cb_grade", "sl_grade", "ch_grade", "cmd_grade",
    ])

    def _pl(r):
        return PitchingLine(
            ip=float(r.ip), hits_allowed=int(r.hits_allowed or 0),
            earned_runs=int(r.earned_runs or 0), walks=int(r.walks or 0),
            strikeouts=int(r.strikeouts or 0),
            home_runs_allowed=int(r.home_runs_allowed or 0),
        )

    df["fip"] = df.apply(lambda r: calc_fip(_pl(r), year=int(r.year)), axis=1)
    # Park-neutralize FIP. A pitcher at Coors (PF 1.18) looks ~18% worse
    # than their true ability, so divide their FIP by the park factor.
    df["park_factor"] = df["team"].apply(park_factor)
    df["fip"] = df["fip"] / df["park_factor"].where(df["park_factor"] > 0, 1.0)
    df["bf"] = (df["ip"].astype(float) * 3 + df["hits_allowed"] + df["walks"]).astype(int)
    df["k_pct"] = df["strikeouts"] / df["bf"].replace(0, np.nan)
    df["bb_pct"] = df["walks"] / df["bf"].replace(0, np.nan)
    df["hr_per_9"] = df["home_runs_allowed"] / (df["ip"] / 9).replace(0, np.nan)
    # K/BB ratio matches what the MiLBe `pitching_kbb` factors were fit on.
    df["kbb"] = df["strikeouts"] / df["walks"].clip(lower=1)
    df["is_starter_role"] = (
        df["games_started"].fillna(0).astype(float) /
        df["games_pitched"].replace(0, np.nan).astype(float)
    ) > 0.5

    def _factor_lookup(league, level, year):
        return get_factor_with_level_fallback(
            pitching_factors, pitching_level_factors, league, level, year,
        )
    df = _compute_player_year_milbe(df, "fip", "ip", _factor_lookup)

    # Second pitcher factor set: K/BB, applied independently of FIP.
    pitching_kbb_factors = load_league_season_factors().get("pitching_kbb", {})

    def _kbb_factor_lookup(league, level, year):
        return get_factor_with_level_fallback(
            pitching_kbb_factors, pitching_kbb_level_factors, league, level, year,
        )
    df = _compute_player_year_milbe(df, "kbb", "ip", _kbb_factor_lookup)

    df["age_vs_level"] = df["age"] - df["level"].map(age_by_level)
    df["level_rank"] = df["level"].map(LEVEL_RANK)

    first_pro_year = df.groupby("player_id")["year"].min().rename("first_pro_year")
    df = df.merge(first_pro_year, on="player_id", how="left")
    df["effective_draft_year"] = df["draft_year"].fillna(df["first_pro_year"])
    df["years_since_draft"] = df["year"] - df["effective_draft_year"]
    df["dev_stage"] = df["years_since_draft"].apply(dev_stage)

    # Phase C: signed_age — see hitter loop comment.
    first_pro_age = df.groupby("player_id").apply(
        lambda g: g.loc[g["year"].idxmin(), "age"], include_groups=False,
    ).rename("signed_age")
    df = df.merge(first_pro_age, on="player_id", how="left")

    session = Session()
    try:
        outcomes = {
            o.player_id: o
            for o in session.execute(
                select(MLBOutcome)
                .where(MLBOutcome.player_id.in_(df["player_id"].unique().tolist()))
            ).scalars().all()
        }
        sc_rows = session.execute(
            select(
                StatcastPitching.player_id, StatcastPitching.year,
                StatcastPitching.avg_fb_velo, StatcastPitching.avg_fb_spin,
                StatcastPitching.avg_breaking_spin,
                StatcastPitching.xera, StatcastPitching.xwoba_allowed,
            )
        ).all()
    finally:
        session.close()
    sc_df = pd.DataFrame(sc_rows, columns=[
        "player_id", "year",
        "avg_fb_velo", "avg_fb_spin", "avg_breaking_spin",
        "xera", "xwoba_allowed",
    ])
    df = df.merge(sc_df, on=["player_id", "year"], how="left")

    features = []
    for (pid, stage), g in df.groupby(["player_id", "dev_stage"]):
        total_ip = float(g["ip"].sum())
        if total_ip < MIN_IP_STAGE_PITCHER:
            continue

        ip = g["ip"].astype(float)
        milbe_fip = _weighted_mean(g["milbe_fip"], ip)
        milbe_kbb = (_weighted_mean(g["milbe_kbb"], ip)
                     if "milbe_kbb" in g.columns else np.nan)
        raw_fip = _weighted_mean(g["fip"], ip)
        raw_kbb = _weighted_mean(g["kbb"], ip) if "kbb" in g.columns else np.nan
        k_pct = _weighted_mean(g["k_pct"], ip)
        bb_pct = _weighted_mean(g["bb_pct"], ip)
        hr_per_9 = _weighted_mean(g["hr_per_9"], ip)
        # Statcast pitcher (NaN for seasons w/o Savant data)
        sc_fb_velo = _weighted_mean(g["avg_fb_velo"], ip)
        sc_fb_spin = _weighted_mean(g["avg_fb_spin"], ip)
        sc_xera = _weighted_mean(g["xera"], ip)
        sc_xwoba_allowed = _weighted_mean(g["xwoba_allowed"], ip)

        top = g.loc[g["level_rank"].idxmax()]
        age_vs_level = float(top["age_vs_level"]) if pd.notna(top["age_vs_level"]) else np.nan

        outcome = outcomes.get(pid)
        is_starter = bool(g["is_starter_role"].astype(int).sum() > len(g) / 2) if len(g) else True
        # Continuous SP fraction across the dev stage (Step 8.3).
        # IP-weighted ratio of starts to all appearances. Discriminates
        # 80%-SP from 50/50 swingmen — both currently get is_starter=1
        # but their MLB outcomes are different populations.
        gs_total = float(g["games_started"].fillna(0).sum())
        gp_total = float(g["games_pitched"].fillna(0).sum())
        sp_fraction = (gs_total / gp_total) if gp_total > 0 else float("nan")

        features.append({
            "player_id": int(pid),
            "dev_stage": stage,
            "dev_stage_rank": DEV_STAGE_ORDER.get(stage, 0),
            "year": int(g["year"].max()),
            "draft_year": top.get("draft_year"),
            "effective_draft_year": int(top["effective_draft_year"]),
            "years_since_draft": int(g["years_since_draft"].max()),
            "is_international": float(pd.isna(top.get("draft_year"))),
            "signed_age": (float(top["signed_age"])
                           if pd.notna(top.get("signed_age")) else np.nan),

            "milbe_fip": milbe_fip,
            "milbe_kbb": milbe_kbb,
            # Age-adjusted versions — see hitter age_adjusted_milbe_woba
            # comment. ``-0.10`` FIP per year young (lower is better);
            # ``+0.012`` K-BB% per year young (higher is better).
            "age_adjusted_milbe_fip": (
                milbe_fip - 0.10 * max(0.0, -age_vs_level)
                if pd.notna(milbe_fip) and pd.notna(age_vs_level)
                else milbe_fip
            ),
            "age_adjusted_milbe_kbb": (
                milbe_kbb + 0.012 * max(0.0, -age_vs_level)
                if pd.notna(milbe_kbb) and pd.notna(age_vs_level)
                else milbe_kbb
            ),
            "raw_fip": raw_fip,
            "raw_kbb": raw_kbb,
            "k_pct": k_pct,
            "bb_pct": bb_pct,
            "k_minus_bb_pct": (k_pct - bb_pct) if pd.notna(k_pct) and pd.notna(bb_pct) else np.nan,
            "hr_per_9": hr_per_9,
            "total_ip": total_ip,
            # log1p(IP) — see hitter loop comment on sample_pa_log.
            "sample_ip_log": float(np.log1p(total_ip)),

            "highest_level": top["level"],
            "highest_level_rank": int(top["level_rank"]),
            "primary_league": top["league"],
            "age_vs_level": age_vs_level,
            "milbe_factor_is_fallback": (
                pd.isna(top["league"]) or top["league"] is None
                or bool(pitching_fallback_flags.get(
                    (str(top["league"]), int(top["year"])), False
                ))
            ),

            "height_inches": top.get("height_inches"),
            "weight_lbs": top.get("weight_lbs"),
            "throws": top.get("throws"),
            "is_starter": float(is_starter),
            "sp_fraction": sp_fraction,
            "position": top.get("position") or top.get("primary_position"),

            "draft_round": top.get("draft_round"),
            "draft_pick_log": (np.log1p(top["draft_pick"])
                               if pd.notna(top.get("draft_pick")) else np.nan),
            "signing_bonus_log": (np.log1p(top["signing_bonus"])
                                  if pd.notna(top.get("signing_bonus")) else np.nan),

            "fg_fv": top.get("fg_fv") if pd.notna(top.get("fg_fv")) else np.nan,
            "pipeline_fv": top.get("pipeline_fv") if pd.notna(top.get("pipeline_fv")) else np.nan,
            "fv_blend": _fv_blend(top.get("fg_fv"), top.get("pipeline_fv")),
            "fb_grade": top.get("fb_grade") if pd.notna(top.get("fb_grade")) else np.nan,
            "cb_grade": top.get("cb_grade") if pd.notna(top.get("cb_grade")) else np.nan,
            "sl_grade": top.get("sl_grade") if pd.notna(top.get("sl_grade")) else np.nan,
            "ch_grade": top.get("ch_grade") if pd.notna(top.get("ch_grade")) else np.nan,
            "cmd_grade": top.get("cmd_grade") if pd.notna(top.get("cmd_grade")) else np.nan,

            "is_mlber": bool(outcome.is_mlber) if outcome else False,
            "is_star": bool(outcome.is_star) if outcome else False,
            "career_war": float(outcome.career_war or 0.0) if outcome else 0.0,
            "career_ip": float(outcome.career_ip or 0.0) if outcome else 0.0,
            "peak_season_war": float(outcome.peak_season_war or 0.0) if outcome else 0.0,
            "has_outcome": outcome is not None,

            # Injury history (cumulative through this dev_stage's
            # year). The strongest pitcher-specific career signal we
            # don't currently use: TJ history, total IL exposure, and
            # arm-specific injury count are all major outcome drivers.
            **{
                f"injury_{k}": v for k, v in
                _injury_at_year(injury_timelines, int(pid),
                                int(g["year"].max())).items()
            },

            # Statcast (MLB-only, populated ≥ 2016)
            "sc_avg_fb_velo": sc_fb_velo,
            "sc_avg_fb_spin": sc_fb_spin,
            "sc_xera": sc_xera,
            "sc_xwoba_allowed": sc_xwoba_allowed,
        })

    result = pd.DataFrame(features)
    result = _attach_trajectory_features(
        result, metric_cols=["milbe_fip", "milbe_kbb", "k_pct", "bb_pct"],
    )
    n_fallback = int(result["milbe_factor_is_fallback"].sum()) if "milbe_factor_is_fallback" in result.columns else 0
    logger.info(
        "Built %d pitcher feature rows (%d players, %d MLBers, %d Stars, "
        "%d on fallback factors)",
        len(result), result["player_id"].nunique(),
        int(result["is_mlber"].sum()), int(result["is_star"].sum()),
        n_fallback,
    )
    if persist_cache:
        _save_cache(result, "pitcher_features")
    return result


# ---------------------------------------------------------------------------
# Per-year trajectory (for card Production section)
# ---------------------------------------------------------------------------
def build_production_data(
    player_ids: set[int],
    player_type: str = "hitter",
) -> dict[int, list[dict]]:
    """For each player, return per-year production rows in their primary league.

    Used by the card's Production section. Each row contains:
      year, league, level, volume (PA or IP), raw_stat, milbe_stat.

    "Primary league" per year = the league where they played the most that year.
    """
    if not player_ids:
        return {}

    factors_by_kind = load_league_season_factors()
    level_factors_by_kind = load_level_year_factors()
    if player_type == "hitter":
        factors = factors_by_kind.get("batting", {})
        level_factors = level_factors_by_kind.get("batting", {})
    else:
        factors = factors_by_kind.get("pitching", {})
        level_factors = level_factors_by_kind.get("pitching", {})

    session = Session()
    try:
        if player_type == "hitter":
            rows = session.execute(
                select(
                    Season.player_id, Season.year, Season.league, Season.level,
                    BattingStats.pa, BattingStats.ab, BattingStats.hits,
                    BattingStats.doubles, BattingStats.triples,
                    BattingStats.home_runs, BattingStats.walks,
                    BattingStats.strikeouts, BattingStats.hbp,
                )
                .join(Season.batting)
                .where(Season.player_id.in_(player_ids))
                .where(Season.level.is_not(None))
            ).all()
            if not rows:
                return {}
            df = pd.DataFrame(rows, columns=[
                "player_id", "year", "league", "level",
                "pa", "ab", "hits", "doubles", "triples", "home_runs",
                "walks", "strikeouts", "hbp",
            ])
            df["raw_stat"] = df.apply(
                lambda r: calc_woba(BattingLine(
                    pa=int(r.pa), ab=int(r.ab), hits=int(r.hits),
                    doubles=int(r.doubles), triples=int(r.triples),
                    home_runs=int(r.home_runs), walks=int(r.walks),
                    strikeouts=int(r.strikeouts), hbp=int(r.hbp or 0),
                ), year=int(r.year)),
                axis=1,
            )
            df["volume"] = df["pa"]
        else:
            rows = session.execute(
                select(
                    Season.player_id, Season.year, Season.league, Season.level,
                    PitchingStats.ip, PitchingStats.hits_allowed,
                    PitchingStats.earned_runs, PitchingStats.walks,
                    PitchingStats.strikeouts, PitchingStats.home_runs_allowed,
                )
                .join(Season.pitching)
                .where(Season.player_id.in_(player_ids))
                .where(Season.level.is_not(None))
            ).all()
            if not rows:
                return {}
            df = pd.DataFrame(rows, columns=[
                "player_id", "year", "league", "level",
                "ip", "hits_allowed", "earned_runs", "walks",
                "strikeouts", "home_runs_allowed",
            ])
            df["raw_stat"] = df.apply(
                lambda r: calc_fip(PitchingLine(
                    ip=float(r.ip), hits_allowed=int(r.hits_allowed or 0),
                    earned_runs=int(r.earned_runs or 0), walks=int(r.walks or 0),
                    strikeouts=int(r.strikeouts or 0),
                    home_runs_allowed=int(r.home_runs_allowed or 0),
                ), year=int(r.year)),
                axis=1,
            )
            df["volume"] = df["ip"]
    finally:
        session.close()

    df["factor"] = df.apply(
        lambda r: get_factor_with_level_fallback(
            factors, level_factors, r["league"], r["level"], int(r["year"]),
        ),
        axis=1,
    )
    df["milbe_stat"] = df["raw_stat"] * df["factor"]

    out: dict[int, list[dict]] = {}
    for pid, grp in df.groupby("player_id"):
        yearly = []
        for year, yg in grp.groupby("year"):
            valid = yg[yg["volume"] > 0]
            if valid.empty:
                continue
            # Primary league for this year = league with most PA/IP
            primary_row = valid.loc[valid["volume"].idxmax()]
            total_vol = float(valid["volume"].sum())
            # Volume-weighted raw & milbe
            raw = float(np.average(valid["raw_stat"], weights=valid["volume"]))
            milbe = float(np.average(valid["milbe_stat"], weights=valid["volume"]))
            yearly.append({
                "year": int(year),
                "league": primary_row["league"],
                "level": primary_row["level"],
                "volume": total_vol,
                "raw_stat": raw,
                "milbe_stat": milbe,
            })
        if yearly:
            yearly.sort(key=lambda x: x["year"])
            out[int(pid)] = yearly
    return out
