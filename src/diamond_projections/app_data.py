"""Data layer for the Streamlit app.

Builds the full prospects DataFrame the app's table view consumes.
Mirrors the per-prospect projection logic from
``cli.rankings`` but returns ALL current prospects (not just top N) so
that the UI can sort + filter freely.

Heavy work — feature build, comp-model load, per-prospect projection —
should be wrapped by the caller with ``@st.cache_data`` /
``@st.cache_resource``.
"""

from __future__ import annotations

import functools
import json
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select

from diamond_projections.config import DATA_DIR
from diamond_projections.db import Session
from diamond_projections.features import build_hitter_features, build_pitcher_features
from diamond_projections.model import (
    CompModel,
    headline,
    load_comp_model,
    predict_prospects,
)
from diamond_projections.milbe import MIN_IP_PITCHING, MIN_PA_BATTING
from diamond_projections.models import (
    BattingStats,
    PitchingStats,
    Player,
    Season,
)

logger = logging.getLogger(__name__)

_TEAM_PARENT_MAP_PATH: Path = Path(DATA_DIR) / "cache" / "team_parent_map.json"
# `parentOrgName` for college / amateur teams. Treat as no-affiliation —
# the user expects "Org" to be a pro org.
_NON_PRO_PARENT = "Office of the Commissioner"

PROSPECT_WINDOW_YEARS = 6
_LEVEL_RANK = {"MLB": 7, "AAA": 6, "AA": 5, "A+": 4, "A": 3, "Rookie": 2, "College": 1}

# MLB rookie-eligibility limits (per MLB rule 9.05). The official rule is
# >130 MLB PAs (hitters) OR >50 MLB IPs (pitchers) OR >45 days on an active
# roster (excluding September call-ups). The DB doesn't track active-roster
# days, so this is a PA/IP-only proxy — a player whose brief callups never
# crossed the PA/IP bar but did pile up roster days will read as still-
# rookie-eligible here. The affected population is small (most callups
# generate at least some PAs/IPs), but the gap is documented on the
# Methodology page.
# MLB's official rookie cap is **130 at-bats**, not PA. BB / HBP /
# sacs add ~10-15% to PA, so 130 AB ≈ 145 PA in practice. Using the
# 130 PA threshold incorrectly dropped current-season debuts like
# Konnor Griffin (144 MLB PA, MLB Pipeline #1) from our top 100
# even though they were still rookie-eligible under MLB's rule.
ROOKIE_PA_LIMIT = 145
ROOKIE_IP_LIMIT = 50

# Stricter "actual prospect" cutoff — anyone whose MLB time is more than
# a brief debut stint falls off the list. Useful when the user wants to
# exclude even rookie-eligible players who've already had a meaningful
# big-league look.
STRICT_PROSPECT_PA_LIMIT = 50
STRICT_PROSPECT_IP_LIMIT = 20

# Service-time-based "young player" definition (replaces the prior
# PA/IP-only cap). A prospect counts as "young" if:
#   - they're rookie-eligible (≤145 PA / ≤50 IP), OR
#   - they debuted within ``YOUNG_SERVICE_YEARS`` AND age ≤ ``YOUNG_AGE_CAP``.
# This is closer to MLB's industry concept of "pre-arbitration talent
# under team control" than the old PA-only cap, which arbitrarily
# dropped fast-tracked teens like Caminero (debut 2024, age 22,
# 1000+ MLB PA → past 500 cap) even though they're squarely in
# the "young controllable player" cohort. The PA-only cap kept
# 28-year-old AAAA types like Evan White (debut 2020, 306 MLB PA)
# in the pool — those are now correctly filtered by the age cap.
YOUNG_SERVICE_YEARS = 3   # ≈ pre-arb window
YOUNG_AGE_CAP = 27        # backstop against AAAA / fringe-MLB veterans
# Kept for back-compat with code paths that haven't migrated to the
# service-time definition yet.
YOUNG_PA_LIMIT = 500
YOUNG_IP_LIMIT = 200


def load_mlb_service() -> pd.DataFrame:
    """Per-player MLB-career service signals.

    Returns DataFrame with:
      * ``mlb_pa`` — career MLB plate appearances (hitter signal)
      * ``mlb_ip`` — career MLB innings pitched (pitcher signal)
      * ``mlb_debut_year`` — first year with ANY MLB stat row

    Service days are not exposed by MLB StatsAPI's `Person` endpoint
    (only ``mlbDebutDate``, no roster-day tally), so we approximate
    service time via debut year — `current_year - mlb_debut_year`
    overestimates true service slightly (players go on/off roster)
    but is the right shape: 0 = rookie / sophomore, 3+ = arb-eligible.

    Combined with age, this lets the prospects-table scope key on
    "young player still developing" rather than just MLB PA volume
    (the prior brittle threshold dropped fast-tracked teen rookies).
    """
    from sqlalchemy import func, select as sa_select

    from diamond_projections.models import (
        BattingStats, PitchingStats, Season,
    )

    sess = Session()
    try:
        h_rows = sess.execute(
            sa_select(Season.player_id, func.sum(BattingStats.pa).label("mlb_pa"))
            .join(Season.batting)
            .where(Season.level == "MLB")
            .group_by(Season.player_id)
        ).all()
        p_rows = sess.execute(
            sa_select(Season.player_id, func.sum(PitchingStats.ip).label("mlb_ip"))
            .join(Season.pitching)
            .where(Season.level == "MLB")
            .group_by(Season.player_id)
        ).all()
        debut_rows = sess.execute(
            sa_select(Season.player_id,
                      func.min(Season.year).label("mlb_debut_year"))
            .where(Season.level == "MLB")
            .group_by(Season.player_id)
        ).all()
    finally:
        sess.close()

    h_df = pd.DataFrame(h_rows, columns=["player_id", "mlb_pa"])
    p_df = pd.DataFrame(p_rows, columns=["player_id", "mlb_ip"])
    d_df = pd.DataFrame(debut_rows, columns=["player_id", "mlb_debut_year"])
    out = (
        h_df.merge(p_df, on="player_id", how="outer")
            .merge(d_df, on="player_id", how="outer")
    )
    out["mlb_pa"] = out["mlb_pa"].fillna(0).astype(int)
    out["mlb_ip"] = out["mlb_ip"].fillna(0.0).astype(float)
    # mlb_debut_year is intentionally nullable — caller distinguishes
    # "never debuted" from "debuted in year X".
    return out


def mlb_org_names() -> list[str]:
    """The 30 MLB org names used by the rest of the app. Derived from the
    cached ``team_parent_map`` so it stays in sync with whatever
    ``parentOrgName`` values the MLB API returns.
    """
    parents = sorted(set(load_team_parent_map().values()))
    # Belt-and-suspenders: drop any "Office of..."-style amateur entries
    # that might slip through if the cache structure changes.
    return [p for p in parents if "Commissioner" not in p]


def load_team_parent_map(force_refresh: bool = False) -> dict[str, str]:
    """team_name → parent MLB org. Cached on disk; refreshes from the MLB
    Stats API only when missing or ``force_refresh=True``.

    Affiliations change year to year, so this is a snapshot — but it's
    correct enough for browsing purposes and shouldn't drift catastrophically.
    """
    if not force_refresh and _TEAM_PARENT_MAP_PATH.exists():
        try:
            return json.loads(_TEAM_PARENT_MAP_PATH.read_text())
        except json.JSONDecodeError:
            logger.warning("Corrupt team_parent_map.json — refetching")

    import httpx

    sport_ids = "1,11,12,13,14,16,17,21,22,23"
    url = "https://statsapi.mlb.com/api/v1/teams"
    logger.info("Fetching team→parent-org map from MLB Stats API")
    resp = httpx.get(url, params={"sportIds": sport_ids}, timeout=30.0)
    resp.raise_for_status()
    teams = resp.json().get("teams", [])
    mapping: dict[str, str] = {}
    for t in teams:
        name = t.get("name")
        parent = t.get("parentOrgName")
        if not name or not parent or parent == _NON_PRO_PARENT:
            continue
        mapping[name] = parent
    _TEAM_PARENT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    _TEAM_PARENT_MAP_PATH.write_text(json.dumps(mapping, indent=2, sort_keys=True))
    logger.info("Saved %d team→parent entries to %s",
                len(mapping), _TEAM_PARENT_MAP_PATH)
    return mapping


def load_mlb_pipeline_top100(year: int = 2026) -> pd.DataFrame:
    """MLB Pipeline's official Top-100 prospects list as a DataFrame.

    Columns: ``rank`` (1-100), ``mlb_id``, ``name``, ``position``,
    ``birth_date``, ``eta``. No DB persistence — fetched live from
    MLB.com's GraphQL endpoint and used by the Top-100 comparison
    page. The list is updated weekly-ish; the Streamlit-cached wrapper
    in ``load_mlb_pipeline_top100_cached`` holds the response for an
    hour to keep page loads snappy.
    """
    from diamond_projections.pipeline_ingest import fetch_mlb_pipeline_top100
    arr = fetch_mlb_pipeline_top100(year)
    rows = []
    for e in arr:
        pe = e.get("playerEntity") or {}
        p = (pe.get("player") or {})
        if not p.get("id"):
            continue
        rows.append({
            "rank": e.get("rank"),
            "mlb_id": int(p["id"]),
            "name": p.get("fullName") or "",
            "position": (pe.get("position") or "").strip() or None,
            "birth_date": p.get("birthDate"),
            "eta": pe.get("eta"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("rank").reset_index(drop=True)
    return df


def load_mlb_pipeline_top100_cached(year: int = 2026) -> pd.DataFrame:
    """1-hour Streamlit-cached wrapper around ``load_mlb_pipeline_top100``.

    Defined unconditionally at module top-level (so re-imports always
    bind the name), then conditionally wrapped with ``st.cache_data``
    just below. The fallback path runs uncached, which is fine for
    CLI / test usage; in the Streamlit app the wrapped version is
    what gets called and the live response is cached for an hour.
    """
    return load_mlb_pipeline_top100(year)


try:
    import streamlit as _st_for_top100
    load_mlb_pipeline_top100_cached = _st_for_top100.cache_data(
        show_spinner="Fetching MLB Pipeline Top 100…", ttl=3600,
    )(load_mlb_pipeline_top100_cached)
except ImportError:
    pass


# Volume floors for "trustworthy" dev_stage selection. A stage below
# these is a thin sample (e.g., a current-year cup of coffee), and
# projection from it is dominated by small-sample noise. When the
# highest-rank stage is thin, walk back to the highest-rank stage
# that clears the floor.
_TRUSTED_STAGE_MIN_PA = 200.0
_TRUSTED_STAGE_MIN_IP = 50.0
# Promotion-window floor: a thin-sample stage IS trusted if it
# represents a promotion to a HIGHER level than any earlier
# trusted stage. The 100 PA / 25 IP floor only kicks in via
# `_pick_projection_row`'s promotion check below.
_PROMOTION_MIN_PA = 100.0
_PROMOTION_MIN_IP = 25.0


def _is_trusted_stage(row: pd.Series) -> bool:
    pa = row.get("total_pa")
    if pd.notna(pa) and float(pa) >= _TRUSTED_STAGE_MIN_PA:
        return True
    ip = row.get("total_ip")
    if pd.notna(ip) and float(ip) >= _TRUSTED_STAGE_MIN_IP:
        return True
    return False


def _is_promotion_stage(row: pd.Series, prior_max_level: int) -> bool:
    """A thin-sample stage counts as trusted IF it represents a
    promotion to a higher level than the player has reached at any
    fully-sampled stage. Lets Josue De Paula's mid-May AA sample
    (147 PA) be picked over his stall year at A+, while leaving
    Mayer's 121 MLB PA in 2026 alone (he was already at MLB in his
    Draft+4 stage with 329 trusted PA, so it's not a promotion).
    """
    lvl = row.get("highest_level_rank")
    if lvl is None or pd.isna(lvl):
        return False
    if int(lvl) <= prior_max_level:
        return False
    pa = row.get("total_pa")
    if pd.notna(pa) and float(pa) >= _PROMOTION_MIN_PA:
        return True
    ip = row.get("total_ip")
    if pd.notna(ip) and float(ip) >= _PROMOTION_MIN_IP:
        return True
    return False


def _pick_projection_row(player_feat: pd.DataFrame) -> pd.Series:
    """Pick a single feature row for one player to feed into the comp
    model.

    Selection rules (in order):
      1. Latest stage if it's a thin-sample PROMOTION to a higher
         level than any earlier trusted stage. Lets De Paula's
         mid-season AA promotion override his prior-year A+ stall.
      2. Highest-rank dev_stage that clears the standard volume
         floor (200 PA / 50 IP).
      3. Fallback: absolute max-rank row.
    """
    if player_feat.empty:
        raise ValueError("empty player_feat")
    sorted_g = player_feat.sort_values("dev_stage_rank", ascending=False)

    # Pass 1: standard volume-floor pick.
    trusted_pick = None
    for _, row in sorted_g.iterrows():
        if _is_trusted_stage(row):
            trusted_pick = row
            break

    # Pass 2: does the player have a later, thin-sample stage at a
    # HIGHER level than `trusted_pick`? If yes, prefer the promotion.
    prior_max_level = 0
    if trusted_pick is not None:
        lvl = trusted_pick.get("highest_level_rank")
        if lvl is not None and not pd.isna(lvl):
            prior_max_level = int(lvl)
    # Walk from most-recent down to the trusted pick's stage.
    for _, row in sorted_g.iterrows():
        if trusted_pick is not None and (
            row["dev_stage_rank"] <= trusted_pick["dev_stage_rank"]
        ):
            break
        if _is_promotion_stage(row, prior_max_level):
            return row

    if trusted_pick is not None:
        return trusted_pick
    return sorted_g.iloc[0]


def _latest_per_player(feat: pd.DataFrame) -> pd.DataFrame:
    """Pick one feature row per player for projection — the highest-rank
    dev_stage that clears the volume floor (or the max-rank stage if
    no row qualifies)."""
    if feat.empty:
        return feat
    sorted_feat = feat.sort_values(
        ["player_id", "dev_stage_rank"], ascending=[True, False]
    )
    pa = sorted_feat.get("total_pa")
    ip = sorted_feat.get("total_ip")
    pa_ok = (pa.fillna(0) >= _TRUSTED_STAGE_MIN_PA) if pa is not None else False
    ip_ok = (ip.fillna(0) >= _TRUSTED_STAGE_MIN_IP) if ip is not None else False
    sorted_feat = sorted_feat.assign(_trusted=(pa_ok | ip_ok))

    # Promotion-window upgrade: per-player, walk later stages back
    # toward the trusted pick. If a later stage has a strictly higher
    # `highest_level_rank` AND clears the lower promotion floor, treat
    # it as trusted so the pick picks IT over the trusted pick. Mirrors
    # `_pick_projection_row`'s pass 2.
    lvl = sorted_feat.get("highest_level_rank")
    pa_prom = (pa.fillna(0) >= _PROMOTION_MIN_PA) if pa is not None else False
    ip_prom = (ip.fillna(0) >= _PROMOTION_MIN_IP) if ip is not None else False
    promotable = pa_prom | ip_prom
    if lvl is not None:
        # Among each player's trusted rows, the maximum level reached.
        trusted_max = sorted_feat.assign(
            _lvl=lvl.fillna(0).astype(float),
        ).where(sorted_feat["_trusted"]).groupby("player_id")["_lvl"].max()
        trusted_max = trusted_max.reindex(sorted_feat["player_id"]).fillna(-1).values
        is_promotion = (
            promotable & (lvl.fillna(-1).astype(float).values > trusted_max)
        )
        sorted_feat["_trusted"] = sorted_feat["_trusted"] | is_promotion
    # First pass: highest-rank trusted stage per player.
    trusted = sorted_feat[sorted_feat["_trusted"]].drop_duplicates("player_id")
    # Fallback: any player without a trusted row gets their max-rank row.
    fallback = (
        sorted_feat[~sorted_feat["player_id"].isin(trusted["player_id"])]
        .drop_duplicates("player_id")
    )
    out = pd.concat([trusted, fallback]).drop(columns="_trusted")
    return out.sort_index()


def load_player_meta() -> pd.DataFrame:
    """Per-player metadata: name, org, country, latest level/position/age/team/year.

    For players with multiple stints in their latest year, picks the
    highest-level stint (mirrors the rule in ``cli.generate_cards``).
    """
    sess = Session()
    try:
        latest_year = (
            select(Season.player_id, func.max(Season.year).label("max_year"))
            .group_by(Season.player_id)
            .subquery()
        )
        rows = sess.execute(
            select(
                Season.player_id,
                Season.team,
                Season.org,
                Season.level,
                Season.position,
                Season.age,
                Season.year,
            ).join(
                latest_year,
                (Season.player_id == latest_year.c.player_id)
                & (Season.year == latest_year.c.max_year),
            )
        ).all()
        player_attrs = {
            p.id: {"name": p.name_full, "country": p.country or "Unknown"}
            for p in sess.query(Player).all()
        }
    finally:
        sess.close()

    # `Season.org` is null in the current DB (the ingest path that populates
    # `parentOrgName` was added but never backfilled). Fall back to a cached
    # team-name → parent-org map fetched from the MLB Stats API.
    parent_map = load_team_parent_map()

    meta: dict[int, dict] = {}
    for pid, team, org, lvl, pos, age, yr in rows:
        existing = meta.get(pid)
        new_rank = _LEVEL_RANK.get(lvl, 0)
        if existing and _LEVEL_RANK.get(existing["latest_level"], 0) >= new_rank:
            continue
        # Resolve org: explicit DB value first, then team→parent map, then
        # the team name itself (so college / unaffiliated rows still group).
        resolved_org = org or parent_map.get(team or "") or team or "Unknown"
        meta[pid] = {
            "player_id": int(pid),
            "latest_team": team or "",
            "org": resolved_org,
            "latest_level": lvl or "",
            "latest_position": pos or "",
            "latest_age": age,
            "latest_year": yr,
        }

    out = pd.DataFrame(meta.values())
    out["name"] = out["player_id"].map(
        lambda pid: player_attrs.get(pid, {}).get("name", "")
    )
    out["country"] = out["player_id"].map(
        lambda pid: player_attrs.get(pid, {}).get("country", "Unknown")
    )
    return out


def _apply_recent_injury_penalty(
    tier_probs: dict[str, float],
    recent_il_days: float | None,
) -> dict[str, float]:
    """Shift mass from MLBer tiers toward Bust based on recent IL days.

    Recent-injury status is a strong pitcher signal that the kNN can't
    learn directly (historical pool's pre-2010 injury coverage gap),
    so apply it post-comp. Schedule:
      - 0-30 days recent IL:   no penalty
      - 30-180 days:           linear ramp from 0 to 0.20 mass shift
      - 180+ days:             plateau at 0.20

    The shifted mass leaves Elite/All-Star/Starter/Platoon-Bench
    proportionally and lands on Bust.
    """
    if recent_il_days is None or pd.isna(recent_il_days):
        return tier_probs
    days = float(recent_il_days)
    if days <= 30:
        return tier_probs
    # Linear ramp 30→180; plateau at 0.20
    penalty = min(0.20, (days - 30) / 750.0)
    if penalty <= 0:
        return tier_probs
    out = dict(tier_probs)
    bust = out.get("Bust", 0.0)
    non_bust = sum(v for k, v in out.items() if k != "Bust")
    if non_bust <= 0:
        return out
    # Move ``penalty * non_bust`` total mass from non-Bust tiers to Bust,
    # scaling each non-Bust tier by (1 - penalty).
    for k in out:
        if k != "Bust":
            out[k] = out[k] * (1.0 - penalty)
    out["Bust"] = bust + penalty * non_bust
    return out


def _calibrated_project(
    comp_model,
    gbm,
    calibrator,
    row: pd.Series,
    *,
    n_comps: int = 30,
    player_type: str | None = None,
) -> dict:
    """Single-player projection with the GBM blend + calibrator
    pipeline that the rendered card uses, so app numbers match the card.

    Phase 3 (2026-05-07): Tier 8 observed-outcome adjustment removed.
    The pipeline is now: comp model → GBM blend (stage-conditional
    comp_weight; hitter Draft+3/+4/+5+ uses 0.8, all others 0.4) →
    per-bucket Platt calibrator → FV prior. Under YOUNG cap the Tier 8
    hard floor was unreachable and the soft Bayesian update on small
    MLB samples added more noise than signal.
    """
    from diamond_projections.ensemble import predict_ensemble

    level_rank_now = row.get("highest_level_rank")

    if gbm is not None:
        proj = predict_ensemble(comp_model, gbm, row, n_comps=n_comps,
                                comp_weight=None, player_type=player_type)
        # Reconcile the tier distribution with the blended scalars
        # (matches cli.generate_cards).
        tp = dict(proj["tier_probs"])
        raw_star = (tp.get("Elite", 0) or 0) + (tp.get("All-Star", 0) or 0)
        if raw_star > 0 and proj["p_star"] >= 0:
            k = proj["p_star"] / raw_star
            tp["Elite"] = (tp.get("Elite", 0) or 0) * k
            tp["All-Star"] = (tp.get("All-Star", 0) or 0) * k
        new_mid = max(0.0, proj["p_mlber"] - proj["p_star"])
        raw_mid = (tp.get("Starter", 0) or 0) + (tp.get("Platoon-Bench", 0) or 0)
        if raw_mid > 0:
            k2 = new_mid / raw_mid
            tp["Starter"] = (tp.get("Starter", 0) or 0) * k2
            tp["Platoon-Bench"] = (tp.get("Platoon-Bench", 0) or 0) * k2
        tp["Bust"] = max(0.0, 1.0 - proj["p_mlber"])
        s = sum(tp.values())
        if s > 0:
            tp = {k: v / s for k, v in tp.items()}
        proj["tier_probs"] = tp
    else:
        proj = comp_model.project(row, n_comps=n_comps)

    if calibrator is not None:
        # Pass fv_blend (mean of FG + Pipeline FVs) for the FV prior
        # lookup; falls back to fg_fv when blend is NaN. The calibrator's
        # FV prior was originally fit on fg_fv values, but the LUT key
        # is "FV bucket" which is source-agnostic — feeding the blend
        # lets prospects benefit from Pipeline's input where it
        # disagrees with FG.
        fv_for_prior = row.get("fv_blend")
        if fv_for_prior is None or pd.isna(fv_for_prior):
            fv_for_prior = row.get("fg_fv")
        proj["tier_probs"] = calibrator.transform_tier_probs(
            proj["tier_probs"],
            level_rank=level_rank_now,
            fg_fv=fv_for_prior,
            dev_stage=row.get("dev_stage"),
            position_group=row.get("position_group"),
            player_type=player_type,
        )

    # Recent-injury post-comp adjustment (pitcher only). The kNN
    # captures career tj_history but treats "TJ 8 years ago, healthy
    # since" identically to "TJ this year." Apply a mass-shift toward
    # Bust scaled by recent IL days; sidesteps the historical-pool
    # injury-coverage asymmetry that killed the kNN-feature attempt.
    if player_type == "pitcher":
        proj["tier_probs"] = _apply_recent_injury_penalty(
            proj["tier_probs"], row.get("injury_recent_il_days", 0.0),
        )

    proj["p_mlber"] = 1.0 - proj["tier_probs"].get("Bust", 0.0)
    proj["p_star"] = (
        proj["tier_probs"].get("Elite", 0.0)
        + proj["tier_probs"].get("All-Star", 0.0)
    )
    if proj["tier_probs"]:
        proj["role_tier"] = max(proj["tier_probs"], key=proj["tier_probs"].get)

    return proj


_AUTO = object()


def _calibrated_predict_prospects(
    comp_model,
    gbm,
    calibrator,
    prospects_df: pd.DataFrame,
    *,
    n_comps: int = 30,
    player_type: str | None = None,
) -> pd.DataFrame:
    """Drop-in replacement for ``model.predict_prospects`` that applies
    the same blend+calibrate steps as the rendered card.

    Phase 3 (2026-05-07): Tier 8 observed-outcome adjustment removed.
    Under the YOUNG cap (≤500 PA / ≤200 IP) for the prospects table,
    the hard floor (≥500 PA / 200 IP) basically can't fire and the
    soft Bayesian update on small-sample MLB rate stats added more
    noise than signal. The model is now pure comp + GBM + per-bucket
    Platt + FV prior.
    """
    rows = []
    for _, row in prospects_df.iterrows():
        proj = _calibrated_project(comp_model, gbm, calibrator, row,
                                   n_comps=n_comps,
                                   player_type=player_type)
        probs = proj["tier_probs"]
        out = {
            "player_id": int(row["player_id"]),
            "dev_stage": row["dev_stage"],
            "year": row.get("year"),
            "p_elite":   probs.get("Elite", 0.0) or 0.0,
            "p_allstar": probs.get("All-Star", 0.0) or 0.0,
            "p_starter": probs.get("Starter", 0.0) or 0.0,
            "p_platoon": probs.get("Platoon-Bench", 0.0) or 0.0,
            "p_bust":    probs.get("Bust", 0.0) or 0.0,
            "p_mlber":   proj["p_mlber"],
            "p_star":    proj["p_star"],
            "projected_career_war": proj["projected_career_war"],
            "projected_peak_war":   proj["projected_peak_war"],
            "role_tier":    proj["role_tier"],
            "n_comps_used": proj["n_comps_used"],
        }
        # Distributional WAR output — surface the comp-pool quantiles
        # alongside the mean so the table view exposes uncertainty.
        # For a "projected 8 WAR" prospect, a (p10=1, p50=5, p90=22)
        # spread says "bust or star, with the mean dragged up by the
        # tail"; (p10=6, p50=8, p90=11) says "tight comp distribution,
        # the 8 is a real estimate". Conservative-path ship 2026-05-19.
        cw_b = proj.get("career_war_bands") or {}
        pk_b = proj.get("peak_war_bands") or {}
        out["career_war_p10"] = float(cw_b.get("p10", 0.0) or 0.0)
        out["career_war_p50"] = float(cw_b.get("p50", 0.0) or 0.0)
        out["career_war_p90"] = float(cw_b.get("p90", 0.0) or 0.0)
        out["peak_war_p10"] = float(pk_b.get("p10", 0.0) or 0.0)
        out["peak_war_p50"] = float(pk_b.get("p50", 0.0) or 0.0)
        out["peak_war_p90"] = float(pk_b.get("p90", 0.0) or 0.0)
        for k in ("milbe_woba", "milbe_fip", "k_pct", "bb_pct",
                  "age_vs_level", "highest_level",
                  "primary_league", "total_pa", "total_ip",
                  "effective_draft_year", "years_since_draft"):
            if k in row.index:
                out[k] = row[k]
        rows.append(out)
    return pd.DataFrame(rows)


def _attach_headline(df: pd.DataFrame) -> pd.DataFrame:
    def _hl(r):
        tp = {
            "Elite": r["p_elite"],
            "All-Star": r["p_allstar"],
            "Starter": r["p_starter"],
            "Platoon-Bench": r["p_platoon"],
            "Bust": r["p_bust"],
        }
        h, t = headline(tp)
        return pd.Series({"headline": h, "headline_tier": t})

    df[["headline", "headline_tier"]] = df.apply(_hl, axis=1)
    return df


def _current_feature_year(features_df: pd.DataFrame) -> int:
    """Most recent year present in the feature parquet — same as the
    ``cur_year`` derived inside ``build_prospects_table``."""
    if features_df.empty:
        from datetime import datetime
        return datetime.now().year
    return int(features_df["year"].max())


@functools.lru_cache(maxsize=8)


@functools.lru_cache(maxsize=8)
def _qualifying_sample_table(year: int) -> pd.DataFrame:
    """Cached per-year DataFrame from ``_current_year_sample_flags``.
    Card-payload code calls the per-player check on every render; the
    bulk DataFrame is computed once and looked up per-player after.
    Audit fix 2026-05-03 — replaces 2 SQL round-trips per card with
    a single dict lookup after the first build."""
    return _current_year_sample_flags(year).set_index("player_id")


def _player_has_current_year_qualifying_sample(
    player_id: int, player_type: str, year: int,
) -> bool:
    """Cheap per-player lookup against the cached bulk table."""
    table = _qualifying_sample_table(year)
    if player_id not in table.index:
        return False
    row = table.loc[player_id]
    if player_type == "hitter":
        return int(row.get("current_year_pa", 0)) >= MIN_PA_BATTING
    return float(row.get("current_year_ip", 0.0)) >= MIN_IP_PITCHING


def _current_year_sample_flags(year: int) -> pd.DataFrame:
    """Per-player current-year PA / IP totals + qualifying-sample flag.

    Tier 6B #10 — a 2026 prospect with 30 PA falls below the MiLBe
    sample floor (`milbe.MIN_PA_BATTING=50`) and gets translated stats
    that are dominated by their 2025 stint instead. Their card looks
    like a 2026 projection but internally is a 2025 projection
    re-skinned. This flag lets the card render a "Pre-July 2026
    sample" badge so the reader can downweight the projection until
    real 2026 sample accumulates.

    Different signal from ``milbe_factor_is_fallback`` which fires on
    league-level fallback factors (cell missing transitions), not on
    individual sample size.
    """
    sess = Session()
    try:
        bat = pd.DataFrame(sess.execute(
            select(Season.player_id, func.coalesce(func.sum(BattingStats.pa), 0))
            .join(BattingStats, BattingStats.season_id == Season.id)
            .where(Season.year == year)
            .group_by(Season.player_id)
        ).all(), columns=["player_id", "current_year_pa"])
        pit = pd.DataFrame(sess.execute(
            select(Season.player_id, func.coalesce(func.sum(PitchingStats.ip), 0.0))
            .join(PitchingStats, PitchingStats.season_id == Season.id)
            .where(Season.year == year)
            .group_by(Season.player_id)
        ).all(), columns=["player_id", "current_year_ip"])
    finally:
        sess.close()

    merged = bat.merge(pit, on="player_id", how="outer")
    merged["current_year_pa"] = merged["current_year_pa"].fillna(0).astype(int)
    merged["current_year_ip"] = merged["current_year_ip"].fillna(0.0).astype(float)
    return merged


def build_prospects_table(
    *,
    n_comps: int = 30,
    prospect_window: int = PROSPECT_WINDOW_YEARS,
) -> pd.DataFrame:
    """Project every player with recent activity; return one ranked
    row per player.

    Lower bound (qualification): drafted player with at least one
    MiLB dev_stage row — enforced upstream by ``build_*_features``
    via the ``MIN_PA_STAGE_*`` floors.

    Upper bound (recency): the player's latest dev_stage row's
    ``year`` is within ``prospect_window`` years of the most recent
    year present in features — i.e. they've played somewhere
    recently. Excludes long-retired players. Importantly NOT keyed
    on ``effective_draft_year``, which would have excluded all
    pre-2020-draft active MLBers (Mike Trout, Aaron Judge, etc.)
    and made the "All players" sidebar scope effectively useless.

    The sidebar's prospect-scope filter narrows further (rookie-
    eligible by default; "All players" to see everyone here).
    """
    hitters = build_hitter_features(use_cache=True)
    pitchers = build_pitcher_features(use_cache=True)
    if hitters.empty and pitchers.empty:
        return pd.DataFrame()

    cur_year = int(
        max(
            hitters["year"].max() if not hitters.empty else 0,
            pitchers["year"].max() if not pitchers.empty else 0,
        )
    )
    cutoff = cur_year - prospect_window

    h_lat = _latest_per_player(hitters)
    h_lat = h_lat[h_lat["year"] >= cutoff]
    # Pitchers who took incidental ABs (NL pitcher batting era) get a
    # hitter feature row built off those ABs. They aren't real hitter
    # prospects — drop the row when the latest stage's primary position
    # is "P". Catches Corbin Burnes / Aaron Nola / Adam Wainwright-class
    # players who have 50-200 PA from pitcher hitting and would otherwise
    # rank as hitter prospects with display_position = "P".
    if "position" in h_lat.columns:
        h_lat = h_lat[
            h_lat["position"].fillna("").astype(str).str.upper() != "P"
        ]
    p_lat = _latest_per_player(pitchers)
    p_lat = p_lat[p_lat["year"] >= cutoff]
    # Mirror: drop pitcher feature rows where the player's actual
    # primary position is a hitter slot. (Rare — a position player
    # who threw 1 emergency inning would otherwise show up as a
    # "pitcher prospect".)
    if "position" in p_lat.columns:
        p_lat = p_lat[
            p_lat["position"].fillna("P").astype(str).str.upper().isin(
                ["P", "RHP", "LHP", "SP", "RP", ""]
            )
        ]
    # Final dedup — if a player still appears in both (true two-way
    # below the 1000/200 threshold, e.g., college two-way prospects),
    # pick the side with more volume.
    overlap = set(h_lat["player_id"]) & set(p_lat["player_id"])
    if overlap:
        for pid in list(overlap):
            h_vol = h_lat[h_lat["player_id"] == pid]["total_pa"].sum() if "total_pa" in h_lat.columns else 0
            p_vol = p_lat[p_lat["player_id"] == pid]["total_ip"].sum() if "total_ip" in p_lat.columns else 0
            # 1 IP ~ 4.3 PA; treat 1 IP ~ 3 PA for volume comparison.
            if h_vol >= p_vol * 3:
                p_lat = p_lat[p_lat["player_id"] != pid]
            else:
                h_lat = h_lat[h_lat["player_id"] != pid]

    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.ensemble import load_gbm

    h_model = load_comp_model("hitter")
    p_model = load_comp_model("pitcher")
    if h_model is None or p_model is None:
        raise RuntimeError("Comp models missing — run `diamond train-comp-models` first.")

    h_gbm = load_gbm("hitter")
    p_gbm = load_gbm("pitcher")
    h_calibrator = load_calibrator("hitter")
    p_calibrator = load_calibrator("pitcher")

    # Throws lookup for LHP / RHP labels on pitchers.
    sess = Session()
    try:
        throws_rows = sess.execute(
            select(Player.id, Player.throws)
        ).all()
    finally:
        sess.close()
    throws_map = {int(pid): (t or "R") for pid, t in throws_rows}

    parts: list[pd.DataFrame] = []
    if not h_lat.empty:
        # Use the calibrated pipeline so the table's headline / probabilities
        # match what the rendered card displays. (Pre-fix: raw uncalibrated
        # comp output had Drohan at 82% MLBer; the card said 3%.)
        h_pred = _calibrated_predict_prospects(
            h_model, h_gbm, h_calibrator, h_lat, n_comps=n_comps,
            player_type="hitter",
        )
        h_pred["player_type"] = "hitter"
        # Hitter display position: actual primary position from the
        # latest dev-stage row (C / SS / 2B / etc). Falls back to the
        # broader position_group ("OF") when ``position`` is None.
        h_lat = h_lat.copy()
        h_lat["display_position"] = h_lat["position"].where(
            h_lat["position"].notna(), h_lat["position_group"]
        )
        h_pred = h_pred.merge(
            h_lat[["player_id", "position_group", "display_position"]],
            on="player_id", how="left",
        )
        parts.append(h_pred)
    if not p_lat.empty:
        p_pred = _calibrated_predict_prospects(
            p_model, p_gbm, p_calibrator, p_lat, n_comps=n_comps,
            player_type="pitcher",
        )
        p_pred["player_type"] = "pitcher"
        # Pitcher display position: LHP / RHP based on Player.throws.
        # The SP / RP split is preserved in ``position_group`` for
        # filtering; the display field is just LHP/RHP since the
        # SP/RP designation is implied by the rankings sidebar's
        # position-group filter and shown there explicitly.
        sp_rp = p_lat[["player_id", "is_starter"]].copy()
        sp_rp["position_group"] = sp_rp["is_starter"].apply(
            lambda v: "SP" if pd.notna(v) and float(v) >= 0.5 else "RP"
        )
        sp_rp["display_position"] = sp_rp["player_id"].apply(
            lambda pid: "LHP" if throws_map.get(int(pid), "R") == "L" else "RHP"
        )
        p_pred = p_pred.merge(
            sp_rp[["player_id", "position_group", "display_position"]],
            on="player_id", how="left",
        )
        parts.append(p_pred)

    df = pd.concat(parts, ignore_index=True)
    # Upside composite. The WAR terms are now gated by calibrated P(MLBer)
    # so high comp-pool career WAR + low calibrated P(MLBer) (e.g. Drohan
    # at 16.6 WAR / 3% MLBer) don't artificially rank above genuine
    # prospects. Pre-calibration, P(Star) was inflated so the original
    # formula `career * 0.5 + peak * 2 + star * 10` worked fine; with
    # calibrated probabilities, P(Star) maxes out around 15-25% so the
    # star-bonus coefficient was bumped to keep its share.
    df["upside"] = (
        (df["projected_career_war"] * 0.5
         + df["projected_peak_war"] * 2.0) * df["p_mlber"]
        + df["p_star"] * 25.0
    )
    df = _attach_headline(df)

    fallback_pieces: list[pd.DataFrame] = []
    for src in (h_lat, p_lat):
        if "milbe_factor_is_fallback" in src.columns:
            fallback_pieces.append(src[["player_id", "milbe_factor_is_fallback"]])
    if fallback_pieces:
        fb = pd.concat(fallback_pieces, ignore_index=True).drop_duplicates("player_id")
        df = df.merge(fb, on="player_id", how="left")

    df = df.merge(load_player_meta(), on="player_id", how="left")

    # MLB service so the app can exclude already-established big-leaguers
    svc = load_mlb_service()
    df = df.merge(svc, on="player_id", how="left")
    df["mlb_pa"] = df["mlb_pa"].fillna(0).astype(int)
    df["mlb_ip"] = df["mlb_ip"].fillna(0.0).astype(float)
    # Years since MLB debut — approximation of service time. NaN
    # debut_year means "never debuted" → treat as 0 service years.
    df["years_since_mlb_debut"] = (
        cur_year - df["mlb_debut_year"]
    ).clip(lower=0)

    # Current-year qualifying-sample flag (Tier 6B #10). Hitters
    # qualify by PA, pitchers by IP — same floors MiLBe uses to
    # accept a (player, year, league) cell into the equivalency fit.
    cy_samples = _current_year_sample_flags(cur_year)
    df = df.merge(cy_samples, on="player_id", how="left")
    df["current_year_pa"] = df["current_year_pa"].fillna(0).astype(int)
    df["current_year_ip"] = df["current_year_ip"].fillna(0.0).astype(float)
    df["has_current_year_qualifying_sample"] = (
        ((df["player_type"] == "hitter")
         & (df["current_year_pa"] >= MIN_PA_BATTING))
        | ((df["player_type"] == "pitcher")
           & (df["current_year_ip"] >= MIN_IP_PITCHING))
    )

    # Rookie-eligibility flags. Require BOTH MLB PA AND MLB IP to be
    # below the rookie cap, regardless of player_type. Hitters
    # naturally have 0 IP so the IP check is a no-op; pitchers
    # naturally have low PA so the PA check is a no-op. The bilateral
    # check catches HITTER → pitcher converters (e.g., Tyler Naquin
    # — primary_position now 'P' so we classify him as pitcher, but
    # he has 2153 career hitter PA from his earlier OF career). A
    # pitcher-only IP check incorrectly flagged him as rookie-
    # eligible because his pitching IP is near zero.
    is_hitter = df["player_type"] == "hitter"
    is_pitcher = df["player_type"] == "pitcher"
    df["is_rookie_eligible"] = (
        (df["mlb_pa"] <= ROOKIE_PA_LIMIT)
        & (df["mlb_ip"] <= ROOKIE_IP_LIMIT)
    )
    df["is_strict_prospect"] = (
        (df["mlb_pa"] <= STRICT_PROSPECT_PA_LIMIT)
        & (df["mlb_ip"] <= STRICT_PROSPECT_IP_LIMIT)
    )
    # "Young player" — (rookie-eligible OR pre-arb by service time)
    # AND under the age cap. The age cap applies in BOTH branches:
    # without it, 35-39yo career-MiLB players with brief MLB callups
    # (e.g., Ali Solis age 39, debut 2012, brief MLB time) slip
    # through the rookie-eligible leg because their mlb_pa stays
    # under the 145-PA cap. The age cap is the backstop against any
    # "technically rookie-eligible by paperwork but clearly post-
    # prospect by every other measure" cases.
    df["is_young_player"] = (
        (df["is_rookie_eligible"]
         | (df["years_since_mlb_debut"].fillna(0) <= YOUNG_SERVICE_YEARS))
        & (df["latest_age"].fillna(99) <= YOUNG_AGE_CAP)
    )

    # "Graduated MLB" — past rookie status AND (age past prospect age
    # OR debuted more than ``YOUNG_SERVICE_YEARS`` ago). The
    # service-time arm catches established big-leaguers under 27 (e.g.
    # a 25yo three-year MLB regular); the age arm catches older fringe
    # MLB / AAAA types regardless of how long ago they debuted.
    df["is_graduated_mlb"] = (
        ((is_hitter & (df["mlb_pa"] > ROOKIE_PA_LIMIT))
         | (is_pitcher & (df["mlb_ip"] > ROOKIE_IP_LIMIT)))
        & (
            (df["latest_age"].fillna(0) >= YOUNG_AGE_CAP)
            | (df["years_since_mlb_debut"].fillna(0) > YOUNG_SERVICE_YEARS)
        )
    )

    # Outer cap — established MLBers and "graduated MLB" veterans
    # don't enter the prospects database at all. The comp pool is
    # unaffected (Trout / Judge / Scherzer / Kershaw are still in the
    # historical pool — that's where they belong).
    df = df[df["is_young_player"] & ~df["is_graduated_mlb"]].copy()

    df = df.sort_values("upside", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df


# ---------------------------------------------------------------------------
# Pre-built table (offline path) — populated by ``cli prebuild-prospects``
# during the offseason refresh and persisted as a SQLite table inside
# ``data/diamond.db``. Streamlit Cloud cold-boots from the DB snapshot,
# so on first page load we read this prebuilt table in ~5s instead of
# running ``build_prospects_table`` (~3 minutes for 9000 prospects).
# ---------------------------------------------------------------------------
_PREBUILT_TABLE = "cached_prospects_table"
_PREBUILT_META_TABLE = "cached_prospects_meta"

_MODEL_ARTIFACT_PATHS = (
    "data/models/hitter_comp_model.pkl",
    "data/models/pitcher_comp_model.pkl",
    "data/models/hitter_calibrator.pkl",
    "data/models/pitcher_calibrator.pkl",
    "data/models/hitter_gbm.pkl",
    "data/models/pitcher_gbm.pkl",
)


def model_artifact_stamp() -> str:
    """Content-based stamp for the comp / calibrator / GBM model pkls.

    Used to:
      1. Cache-bust Streamlit-cached projections/cards when the user
         retrains models locally.
      2. Detect when the prebuilt prospects table in the DB is stale
         relative to the current pkls on disk (see
         ``load_prebuilt_prospects``).

    Content-based, not mtime-based: ``git clone`` resets file mtimes
    on every Streamlit Cloud cold start, which would otherwise make
    every cold boot flag the prebuilt as stale and trigger a 3-minute
    live rebuild. Hashing file sizes + first/last 1KB of each pkl is
    fast (sub-ms) and invariant across clones.
    """
    import hashlib
    import os
    h = hashlib.md5()
    for p in _MODEL_ARTIFACT_PATHS:
        try:
            size = os.path.getsize(p)
            h.update(p.encode())
            h.update(str(size).encode())
            with open(p, "rb") as f:
                h.update(f.read(1024))
                if size > 2048:
                    f.seek(-1024, 2)
                    h.update(f.read(1024))
        except OSError:
            h.update(b"missing")
    return h.hexdigest()[:16]


def save_prebuilt_prospects(df: pd.DataFrame) -> None:
    """Persist ``df`` into the SQLite DB as ``cached_prospects_table``,
    plus a one-row ``cached_prospects_meta`` recording the model
    artifact stamp at build time so ``load_prebuilt_prospects`` can
    detect staleness."""
    from diamond_projections.db import engine
    df.to_sql(_PREBUILT_TABLE, engine, if_exists="replace", index=False)
    stamp = model_artifact_stamp()
    pd.DataFrame([{"key": "model_artifact_stamp", "value": stamp}]).to_sql(
        _PREBUILT_META_TABLE, engine, if_exists="replace", index=False,
    )


# Columns the deployed Streamlit pages assume are present on the
# prospects table. If a stale prebuilt table from a prior schema
# is missing any of these, treat it as invalid and fall back to a
# fresh ``build_prospects_table`` call.
_PROSPECTS_REQUIRED_COLS = (
    "player_id", "name", "player_type", "upside",
    "is_rookie_eligible", "is_strict_prospect", "is_young_player",
)


# Columns that should be bool-typed but come back as int64 from SQLite
# (SQLite has no native bool type). Pandas 3.x is strict: ``df[int_series]``
# is label-indexing, not boolean masking, so streamlit pages like
# ``df[df["is_rookie_eligible"]]`` fail unless we coerce here.
_PROSPECTS_BOOL_COLS = (
    "is_rookie_eligible", "is_strict_prospect", "is_young_player",
    "milbe_factor_is_fallback", "has_current_year_qualifying_sample",
)


def _prebuilt_stamp(engine) -> str | None:
    """Return the model_artifact_stamp recorded at prebuild time, or
    None if the meta table is missing / unreadable."""
    from sqlalchemy import inspect
    if not inspect(engine).has_table(_PREBUILT_META_TABLE):
        return None
    try:
        meta = pd.read_sql(
            f"SELECT value FROM {_PREBUILT_META_TABLE} "
            f"WHERE key='model_artifact_stamp'",
            engine,
        )
        if meta.empty:
            return None
        return str(meta.iloc[0]["value"])
    except Exception:  # noqa: BLE001
        return None


def load_prebuilt_prospects() -> pd.DataFrame | None:
    """Read the prebuilt prospects table if present AND fresh; else None.
    Caller should fall back to ``build_prospects_table`` on None.

    Freshness check: the prebuilt table is stamped with the model-
    artifact content hash at build time. If the current pkls hash to
    something different, the prebuilt's projections are stale relative
    to what the card render / live widgets will produce — return None
    so the caller rebuilds live, preventing the table-vs-card divergence
    users see when models have been retrained since the last prebuild.
    """
    from diamond_projections.db import engine
    from sqlalchemy import inspect
    try:
        if not inspect(engine).has_table(_PREBUILT_TABLE):
            return None
        prebuilt_stamp = _prebuilt_stamp(engine)
        current_stamp = model_artifact_stamp()
        if prebuilt_stamp is None:
            logger.warning(
                "Prebuilt prospects table has no model_artifact_stamp "
                "meta — treating as stale and rebuilding live."
            )
            return None
        if prebuilt_stamp != current_stamp:
            logger.warning(
                "Prebuilt prospects table is stale (stamp %s vs current "
                "%s) — rebuilding live so the table matches the card / "
                "live widgets.",
                prebuilt_stamp, current_stamp,
            )
            return None
        df = pd.read_sql(f"SELECT * FROM {_PREBUILT_TABLE}", engine)
        if df.empty:
            return None
        missing = [c for c in _PROSPECTS_REQUIRED_COLS if c not in df.columns]
        if missing:
            logger.warning(
                "Prebuilt prospects table missing %s — discarding and "
                "rebuilding live.", missing,
            )
            return None
        for c in _PROSPECTS_BOOL_COLS:
            if c in df.columns:
                df[c] = df[c].fillna(0).astype(bool)
        return df
    except Exception as e:  # noqa: BLE001
        logger.warning("load_prebuilt_prospects failed: %s", e)
        return None


try:
    import streamlit as _st

    @_st.cache_data(show_spinner="Loading prospects…")
    def _load_prospects_cached_impl(model_stamp: str) -> pd.DataFrame:
        # NOTE: ``model_stamp`` MUST NOT start with an underscore.
        # Streamlit's @cache_data ignores leading-underscore args when
        # computing the cache key (their convention for un-hashable
        # objects). With ``_stamp`` we were silently ignoring the
        # cache-buster, so retrains never invalidated the cached df.
        prebuilt = load_prebuilt_prospects()
        if prebuilt is not None:
            return prebuilt
        return build_prospects_table()

    def load_prospects_cached() -> pd.DataFrame:
        """Streamlit-cached prospect loader. Tries the prebuilt
        ``cached_prospects_table`` first (fast); falls back to a live
        ``build_prospects_table`` call when the prebuilt is missing
        OR stale relative to the current model pkls.

        Cache key is the ``model_artifact_stamp`` — so a local retrain
        (which changes pkl bytes) invalidates the cache and forces a
        fresh build, matching the freshness check inside
        ``load_prebuilt_prospects``. Without this, the prebuilt would
        be discarded by ``load_prebuilt_prospects`` only on the FIRST
        call after a retrain; Streamlit would then keep serving that
        result indefinitely.
        """
        return _load_prospects_cached_impl(model_artifact_stamp())
except ImportError:
    def load_prospects_cached() -> pd.DataFrame:
        """No-cache fallback when streamlit isn't installed
        (CLI / test usage)."""
        prebuilt = load_prebuilt_prospects()
        if prebuilt is not None:
            return prebuilt
        return build_prospects_table()


# ---------------------------------------------------------------------------
# Detail-panel helpers
# ---------------------------------------------------------------------------
def load_player_trajectory(player_id: int, player_type: str) -> pd.DataFrame:
    """Per-(player, dev_stage) feature rows ordered by dev_stage, for the
    detail panel's year-by-year line chart.
    """
    feats = (
        build_hitter_features(use_cache=True)
        if player_type == "hitter"
        else build_pitcher_features(use_cache=True)
    )
    rows = feats[feats["player_id"] == int(player_id)].copy()
    if rows.empty:
        return rows
    return rows.sort_values("dev_stage_rank").reset_index(drop=True)


def project_one(player_id: int, player_type: str, n_comps: int = 30) -> dict | None:
    """Return projection output for a single player (latest dev stage),
    or None if the player has no feature row.

    Applies the **calibrated** pipeline (GBM blend + isotonic calibrator)
    so the interactive tools next to the rendered card show the same
    numbers as the card itself.
    """
    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.ensemble import load_gbm

    feats = load_player_trajectory(int(player_id), player_type)
    if feats.empty:
        return None
    row = _pick_projection_row(feats)
    model: CompModel | None = load_comp_model(player_type)
    if model is None:
        raise RuntimeError("Comp models missing — run `diamond train-comp-models` first.")

    gbm = load_gbm(player_type)
    calibrator = load_calibrator(player_type)
    proj = _calibrated_project(
        model, gbm, calibrator, row, n_comps=n_comps,
        player_type=player_type,
    )
    proj["feature_row"] = row
    proj["trajectory"] = feats
    return proj


def name_lookup() -> dict[int, str]:
    """player_id → name_full for every player (covers comp pool too)."""
    sess = Session()
    try:
        return {p.id: p.name_full for p in sess.query(Player).all()}
    finally:
        sess.close()


# ---------------------------------------------------------------------------
# Card payload — same shapes that ``cli.generate_cards`` feeds into
# ``cards.render_prospect_card``. Lets the Streamlit detail panel render the
# real PNG card on demand instead of only the simplified inline view.
# ---------------------------------------------------------------------------
def _player_meta(session, player_id: int) -> dict:
    """Latest-season meta for one player + MLB debut info. Mirrors the
    `latest_meta` / `mlb_debut` build in `cli.generate_cards` but for a
    single player.
    """
    from sqlalchemy import func, select as sa_select

    from diamond_projections.models import (
        BattingStats, PitchingStats, Player, ScoutingGrades, Season,
    )

    pl = session.get(Player, int(player_id))
    if pl is None:
        return {}

    latest_year_row = session.execute(
        sa_select(func.max(Season.year))
        .where(Season.player_id == int(player_id))
    ).first()
    latest_year = latest_year_row[0] if latest_year_row else None

    latest_meta: dict = {}
    if latest_year is not None:
        seasons = session.execute(
            sa_select(Season.team, Season.org, Season.level, Season.position,
                      Season.age, Season.year)
            .where(Season.player_id == int(player_id))
            .where(Season.year == latest_year)
        ).all()
        # Highest-level stint within the latest year wins
        for team, org, lvl, pos, age, yr in seasons:
            new_rank = _LEVEL_RANK.get(lvl, 0)
            if not latest_meta or _LEVEL_RANK.get(latest_meta.get("level"), 0) < new_rank:
                latest_meta = {
                    "team": team or "", "org": org or team or "",
                    "level": lvl or "", "position": pos or "",
                    "age": age or "", "year": yr,
                }
        # Apply parent-org map for missing org (mirrors load_player_meta)
        if not latest_meta.get("org") or latest_meta["org"] == latest_meta.get("team"):
            parent = load_team_parent_map().get(latest_meta.get("team", ""))
            if parent:
                latest_meta["org"] = parent

    # MLB debut
    debut_info: dict = {}
    is_pitcher = bool(pl.is_pitcher)
    if is_pitcher:
        row = session.execute(
            sa_select(func.min(Season.year), func.sum(PitchingStats.ip))
            .join(Season.pitching)
            .where(Season.level == "MLB")
            .where(Season.player_id == int(player_id))
        ).first()
        if row and row[0] is not None:
            debut_info = {
                "debut_year": int(row[0]),
                "usage": f"{int(row[1])} IP" if row[1] else None,
            }
    else:
        row = session.execute(
            sa_select(func.min(Season.year), func.sum(BattingStats.pa))
            .join(Season.batting)
            .where(Season.level == "MLB")
            .where(Season.player_id == int(player_id))
        ).first()
        if row and row[0] is not None:
            debut_info = {
                "debut_year": int(row[0]),
                "usage": f"{int(row[1])} PA" if row[1] else None,
            }

    sg = session.query(ScoutingGrades).filter(
        ScoutingGrades.player_id == int(player_id)
    ).first()

    return {
        "player": pl,
        "meta": latest_meta,
        "debut": debut_info,
        "scouting": sg,
    }


def build_card_payload(
    player_id: int,
    player_type: str,
    *,
    n_comps: int = 30,
) -> dict | None:
    """Build the dict payload that ``cards.render_prospect_card`` expects.

    Returns ``None`` if the player has no feature row. Mirrors the
    per-player loop body in ``cli.generate_cards`` but standalone — the
    GBM ensemble blend and calibrator are applied so the displayed
    numbers match the CLI-generated card.
    """
    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.ensemble import load_gbm
    from diamond_projections.features import build_production_data
    from diamond_projections.model import headline as headline_fn

    feats = (
        build_hitter_features(use_cache=True)
        if player_type == "hitter"
        else build_pitcher_features(use_cache=True)
    )
    rows = feats[feats["player_id"] == int(player_id)]
    if rows.empty:
        return None
    row = _pick_projection_row(rows)

    model = load_comp_model(player_type)
    if model is None:
        raise RuntimeError("Comp model missing — run train-comp-models first.")

    gbm = load_gbm(player_type)
    calibrator = load_calibrator(player_type)

    # Shared blend+calibrate path (same one the app's prospects table uses)
    proj = _calibrated_project(
        model, gbm, calibrator, row, n_comps=n_comps,
        player_type=player_type,
    )

    hl, hl_tier = headline_fn(proj["tier_probs"])

    # Odds history — one entry per dev_stage the player has rows for.
    # Each stage runs through the FULL ``_calibrated_project`` pipeline
    # (comp → GBM blend → reconciliation → Platt + FV prior) so the
    # trajectory's current-stage entry exactly matches the headline
    # projection. Previously this used ``build_odds_history`` (raw
    # comp output only) + a standalone calibrator pass, which omitted
    # the GBM blend — that's why the card's "current" tier mix
    # showed e.g. 23/40/11/10/16 while the dashboard headline
    # (blended) said P(MLBer)=89%. Same player, two pipelines.
    _TIER_KEY = {
        "Elite": "p_elite", "All-Star": "p_allstar",
        "Starter": "p_starter", "Platoon-Bench": "p_platoon",
        "Bust": "p_bust",
    }
    player_rows = feats[feats["player_id"] == int(player_id)].sort_values(
        "dev_stage_rank"
    )
    history = []
    for _, hrow in player_rows.iterrows():
        hproj = _calibrated_project(
            model, gbm, calibrator, hrow, n_comps=n_comps,
            player_type=player_type,
        )
        h_tp = hproj["tier_probs"]
        entry = {
            "dev_stage": hrow["dev_stage"],
            "year": hrow.get("year"),
            "p_mlber": float(hproj.get("p_mlber", 0.0) or 0.0),
            "p_star": float(hproj.get("p_star", 0.0) or 0.0),
        }
        for t, k in _TIER_KEY.items():
            entry[k] = float(h_tp.get(t, 0.0) or 0.0)
        history.append(entry)

    # Production rows
    production = build_production_data({int(player_id)}, player_type=player_type)
    production_rows = production.get(int(player_id), [])

    # Comps formatted for card (top 3)
    names = name_lookup()
    comp_rows: list[dict] = []
    if proj.get("comps") is not None and not proj["comps"].empty:
        for _, c in proj["comps"].head(3).iterrows():
            comp_rows.append({
                "name": names.get(int(c["player_id"]), f"id:{int(c['player_id'])}"),
                "similarity": float(c.get("similarity", 0.0)),
                "tier": c.get("tier", "Bust"),
                "career_war": float(c.get("career_war", 0.0) or 0.0),
            })

    # Tier-balance one-liner (Tier 6C #16). The card only renders the
    # top-3 comps, but the model considers ~30 — knowing how many of
    # those landed in each tier makes the headline tangible. e.g.
    # "of 30 comps: 22 Bust · 5 Platoon · 2 Starter · 1 All-Star" lets
    # the reader sanity-check a "Probable Starter" headline against
    # the actual comp set.
    comp_tier_summary: dict[str, int] | None = None
    if proj.get("comps") is not None and not proj["comps"].empty:
        counts = proj["comps"]["tier"].value_counts().to_dict()
        comp_tier_summary = {
            "total": int(len(proj["comps"])),
            "Elite": int(counts.get("Elite", 0)),
            "All-Star": int(counts.get("All-Star", 0)),
            "Starter": int(counts.get("Starter", 0)),
            "Platoon-Bench": int(counts.get("Platoon-Bench", 0)),
            "Bust": int(counts.get("Bust", 0)),
        }

    # Confidence band
    comp_conf = None
    if proj.get("comps") is not None and not proj["comps"].empty:
        mean_sim = float(proj["comps"]["similarity"].mean())
        if mean_sim >= 0.72:
            comp_conf = "High"
        elif mean_sim >= 0.55:
            comp_conf = "Medium"
        else:
            comp_conf = "Low"

    # Player bio + meta (single DB session)
    sess = Session()
    try:
        bundle = _player_meta(sess, int(player_id))
    finally:
        sess.close()
    if not bundle:
        return None
    pl = bundle["player"]
    meta = bundle["meta"]
    sg = bundle["scouting"]
    debut = bundle["debut"]

    # For pitchers, surface "LHP" / "RHP" on the card instead of the
    # generic "P" from primary_position. Hitters already get a specific
    # position (SS / 2B / etc.) via primary_position.
    if player_type == "pitcher":
        card_pos = "LHP" if (pl.throws or "R") == "L" else "RHP"
    else:
        card_pos = meta.get("position") or pl.primary_position or "?"
    player_data = {
        "name": pl.name_full,
        "mlb_id": pl.mlb_id,
        "position": card_pos,
        "age": meta.get("age") or "?",
        "org": meta.get("org", ""),
        "team": meta.get("team", ""),
        "level": meta.get("level", ""),
        "draft_year": pl.draft_year or "",
        "is_international": pl.draft_year is None,
        "signing_bonus": pl.signing_bonus,
        "country": pl.country,
        "height_inches": pl.height_inches,
        "weight_lbs": pl.weight_lbs,
        "player_type": player_type,
        "mlb_debut_year": debut.get("debut_year"),
        "mlb_usage": debut.get("usage"),
        "school_type": sg.school_type if sg else None,
        "fg_fv": sg.fv if sg else None,
        "hit_future": sg.hit_future if sg else None,
        "raw_future": sg.raw_future if sg else None,
        "spd_future": sg.spd_future if sg else None,
        "fld_future": sg.fld_future if sg else None,
        "game_future": sg.game_future if sg else None,
        "fb_grade": sg.fb_grade if sg else None,
        "cmd_grade": sg.cmd_grade if sg else None,
        "milbe_factor_is_fallback": bool(row.get("milbe_factor_is_fallback", False)),
        # Sample-quality / coverage fields used by the card badges
        # (Tier 6C #15): "No FV grade", "MLB-only sample". Surfaced
        # separately from the projection because they describe the
        # prospect's *data*, not their outcome distribution.
        "total_pa": row.get("total_pa"),
        "total_ip": row.get("total_ip"),
        "highest_level": row.get("highest_level"),
        # Tier 6B #10. True when the player has cleared the MiLBe
        # sample floor in the current year — flips False for prospects
        # whose card looks like a 2026 projection but is internally
        # 2025-translated because no 2026 sample qualified yet.
        "has_current_year_qualifying_sample": _player_has_current_year_qualifying_sample(
            int(player_id), player_type, _current_feature_year(feats),
        ),
    }

    projection_data = {
        "tier_probs": proj["tier_probs"],
        "p_mlber": proj["p_mlber"],
        "p_star": proj["p_star"],
        "projected_career_war": proj["projected_career_war"],
        "projected_peak_war": proj["projected_peak_war"],
        "conditional_career_war": proj.get("conditional_career_war"),
        "conditional_peak_war": proj.get("conditional_peak_war"),
        "tier_conditional_war": proj.get("tier_conditional_war"),
        "career_war_bands": proj.get("career_war_bands"),
        "peak_war_bands": proj.get("peak_war_bands"),
        "career_war_samples": proj.get("career_war_samples"),
        "peak_war_samples": proj.get("peak_war_samples"),
        "role_tier": proj["role_tier"],
        "n_comps_used": proj["n_comps_used"],
        "headline": hl,
        "headline_tier": hl_tier,
        "comp_confidence": comp_conf,
        "drift": None,
        "run_delta": None,
        "milbe_woba": row.get("milbe_woba") if player_type == "hitter" else None,
        "milbe_fip": row.get("milbe_fip") if player_type == "pitcher" else None,
        "k_pct": row.get("k_pct"),
        "bb_pct": row.get("bb_pct"),
        "age_vs_level": row.get("age_vs_level"),
        "highest_level": row.get("highest_level"),
        "comp_tier_summary": comp_tier_summary,
    }

    return {
        "player_data": player_data,
        "projection": projection_data,
        "history": history,
        "production": production_rows,
        "comps": comp_rows,
    }


def render_card_from_payload(payload: dict,
                              out_path: Path | None = None) -> Path | None:
    """Render a PNG card from an already-built ``build_card_payload``
    dict. Useful when the caller already has the payload (e.g. the
    Streamlit detail page) and wants the card to use the exact same
    data shown in the on-page charts — no risk of a second payload
    build introducing drift.
    """
    from diamond_projections.cards import render_prospect_card
    from diamond_projections.config import MODEL_VERSION

    if payload is None:
        return None
    if out_path is None:
        out_path = (Path(DATA_DIR) / "cards" /
                    f"{payload['player_data']['name'].replace(' ', '_').replace('/', '_').lower()}.png")
    return render_prospect_card(
        player_data=payload["player_data"],
        projection=payload["projection"],
        odds_history=payload["history"],
        production=payload["production"],
        comps=payload["comps"],
        output_path=out_path,
        model_version=MODEL_VERSION,
        card_format="portrait",
    )


def render_card_to_path(player_id: int, player_type: str,
                        out_dir: Path | None = None) -> Path | None:
    """Build the payload + render the portrait card. Returns the PNG path."""
    payload = build_card_payload(player_id, player_type)
    if payload is None:
        return None
    out_dir = out_dir or (Path(DATA_DIR) / "cards")
    safe = payload["player_data"]["name"].replace(" ", "_").replace("/", "_").lower()
    return render_card_from_payload(payload, out_path=out_dir / f"{safe}.png")


# ---------------------------------------------------------------------------
# Projection trace — instrumented re-run of the pipeline that surfaces
# the value at each step (raw comp → GBM blend → tier reconciliation →
# Platt calibration → FV prior → final). Powers the Trace page.
# ---------------------------------------------------------------------------
_LEVEL_NAME_BY_RANK = {
    1: "DSL/FCL", 2: "Rookie", 3: "A", 4: "A+",
    5: "AA", 6: "AAA", 7: "MLB",
}


def _explain_picked_stage(rows: pd.DataFrame, picked: pd.Series) -> str:
    """Plain-English reason for why ``_pick_projection_row`` chose
    ``picked`` out of ``rows`` — surfaces volume-floor vs promotion-
    window selection on the Trace page."""
    pa = picked.get("total_pa")
    ip = picked.get("total_ip")
    stage = picked.get("dev_stage")
    if pd.notna(pa) and float(pa) >= _TRUSTED_STAGE_MIN_PA:
        return (f"Picked {stage} — cleared the {int(_TRUSTED_STAGE_MIN_PA)} "
                f"PA volume floor ({int(pa)} PA).")
    if pd.notna(ip) and float(ip) >= _TRUSTED_STAGE_MIN_IP:
        return (f"Picked {stage} — cleared the {_TRUSTED_STAGE_MIN_IP:.0f} "
                f"IP volume floor ({float(ip):.0f} IP).")
    lvl = picked.get("highest_level_rank")
    if lvl is not None and not pd.isna(lvl):
        return (f"Picked {stage} — promotion to a higher level "
                f"({picked.get('highest_level')}) with thin sample "
                f"({int(pa or 0)} PA / {float(ip or 0):.0f} IP). The "
                f"promotion-window rule overrides earlier full-volume "
                f"stages at lower levels.")
    return f"Picked {stage} — fallback to absolute max-rank stage."


def build_projection_trace(player_id: int, player_type: str,
                            n_comps: int = 30) -> dict | None:
    """Instrumented projection: returns each pipeline stage's value
    so the Trace page can render the step-by-step walkthrough.

    Returns a dict with:
      ``player_data``        — bio + scouting (same as card payload)
      ``feature_rows``       — all dev_stage rows for this player (each
                               carries raw_woba/raw_fip AND
                               milbe_woba/milbe_fip so the Trace page
                               can show raw → translated side by side)
      ``picked_row``         — the row fed to the comp model
      ``picked_reason``      — plain-English reason for the pick
      ``raw_comp``           — unreconciled tier probs from comp model
      ``gbm_pred``           — GBM-only P(MLBer)/P(Star) for the row
      ``post_blend``         — tier probs after 0.4-comp / 0.6-GBM blend
                               + reconciliation
      ``calibration``        — level_rank, position_group, post-Platt
                               tier probs (no FV prior yet)
      ``fv_prior``           — fv_blend value, stage_weight, post-FV
                               tier probs (None if no FV grade)
      ``final``              — tier probs + headline metrics
      ``comps``              — top-30 comps with their distance-feature
                               breakdown for the top 3
    """
    from diamond_projections.calibrate import load_calibrator
    from diamond_projections.ensemble import load_gbm, predict_ensemble

    feats = (
        build_hitter_features(use_cache=True)
        if player_type == "hitter"
        else build_pitcher_features(use_cache=True)
    )
    rows = feats[feats["player_id"] == int(player_id)]
    if rows.empty:
        return None
    rows_sorted = rows.sort_values("dev_stage_rank")
    picked = _pick_projection_row(rows_sorted)
    picked_reason = _explain_picked_stage(rows_sorted, picked)

    comp_model = load_comp_model(player_type)
    if comp_model is None:
        raise RuntimeError("Comp model missing — run train-comp-models first.")
    gbm = load_gbm(player_type)
    calibrator = load_calibrator(player_type)

    raw_comp = comp_model.project(picked, n_comps=n_comps)
    raw_comp_probs = dict(raw_comp.get("tier_probs") or {})

    # GBM-only scalars (NaN if this dev_stage has no GBM model trained).
    gbm_pred = gbm.predict(picked) if gbm is not None else {
        "p_mlber_gbm": float("nan"), "p_star_gbm": float("nan"),
    }

    # Blended (matches predict_ensemble + the reconciliation in
    # _calibrated_project).
    blended = predict_ensemble(comp_model, gbm, picked, n_comps=n_comps,
                                comp_weight=None, player_type=player_type)
    tp = dict(blended["tier_probs"])
    raw_star = (tp.get("Elite", 0) or 0) + (tp.get("All-Star", 0) or 0)
    if raw_star > 0 and blended["p_star"] >= 0:
        k = blended["p_star"] / raw_star
        tp["Elite"] = (tp.get("Elite", 0) or 0) * k
        tp["All-Star"] = (tp.get("All-Star", 0) or 0) * k
    new_mid = max(0.0, blended["p_mlber"] - blended["p_star"])
    raw_mid = (tp.get("Starter", 0) or 0) + (tp.get("Platoon-Bench", 0) or 0)
    if raw_mid > 0:
        k2 = new_mid / raw_mid
        tp["Starter"] = (tp.get("Starter", 0) or 0) * k2
        tp["Platoon-Bench"] = (tp.get("Platoon-Bench", 0) or 0) * k2
    tp["Bust"] = max(0.0, 1.0 - blended["p_mlber"])
    s = sum(tp.values())
    if s > 0:
        tp = {k: v / s for k, v in tp.items()}
    post_blend_probs = tp

    # Calibration step (Platt scaling per level_rank × position_group),
    # then the FV-prior blend — both live inside transform_tier_probs.
    # We run them separately so the Trace page can show "before FV"
    # vs "after FV" prob shifts.
    level_rank_now = picked.get("highest_level_rank")
    level_int = (int(level_rank_now)
                 if level_rank_now is not None and not pd.isna(level_rank_now)
                 else None)
    fv_for_prior = picked.get("fv_blend")
    if fv_for_prior is None or pd.isna(fv_for_prior):
        fv_for_prior = picked.get("fg_fv")

    if calibrator is not None:
        # Platt-only (no FV prior) — pass fg_fv=None so the FV blend is
        # a no-op and only the Platt curve fires.
        platt_only = calibrator.transform_tier_probs(
            post_blend_probs, level_rank=level_rank_now,
            fg_fv=None, dev_stage=picked.get("dev_stage"),
            position_group=picked.get("position_group"),
        )
        # Full transform (Platt + FV)
        post_fv = calibrator.transform_tier_probs(
            post_blend_probs, level_rank=level_rank_now,
            fg_fv=fv_for_prior, dev_stage=picked.get("dev_stage"),
            position_group=picked.get("position_group"),
        )
    else:
        platt_only = dict(post_blend_probs)
        post_fv = dict(post_blend_probs)

    fv_prior_block = None
    if (fv_for_prior is not None and not pd.isna(fv_for_prior)
            and calibrator is not None):
        fv_prior_block = {
            "fv_blend": float(fv_for_prior),
            "tier_probs_after_fv": post_fv,
        }

    # Final projection — run the canonical pipeline so any future
    # recent-injury adjustment etc. is also visible.
    final = _calibrated_project(comp_model, gbm, calibrator, picked,
                                 n_comps=n_comps, player_type=player_type)

    # Per-season raw + translated rows (Step 1 / Step 2 displays).
    # ``feature_rows`` is already per-dev_stage with both raw_woba/raw_fip
    # AND milbe_woba/milbe_fip alongside K%/BB%, so the trace page can
    # show "raw → translated" directly from there.
    sess = Session()
    try:
        bundle = _player_meta(sess, int(player_id))
    finally:
        sess.close()

    # Comp distance breakdown for the top 3 comps — for each comp,
    # show the per-feature prospect value vs comp value (weighted by
    # the feature's importance in distance). We pull the comp's
    # standardized values from the per-stage pool the model fit on
    # (``pool_meta`` + ``pool_scaled``) so the distance numbers
    # reflect what the kNN actually used.
    comps_df = raw_comp.get("comps")
    feature_breakdown: list[dict] = []
    stage = picked.get("dev_stage")
    pool_meta = (comp_model.pool_meta or {}).get(stage)
    pool_scaled = (comp_model.pool_scaled or {}).get(stage)
    feat_cols = list(comp_model.feature_cols or [])
    if (comps_df is not None and not comps_df.empty
            and pool_meta is not None and pool_scaled is not None
            and len(feat_cols)):
        # Standardize the prospect's vector the same way the pool was
        # standardized so per-feature distances are directly comparable.
        imp = comp_model.imputer.get(stage)
        scl = comp_model.scaler.get(stage)
        if imp is not None and scl is not None:
            try:
                p_vec_raw = picked[feat_cols].astype(float).values.reshape(1, -1)
                # Apply the same all-NaN→50 patch the fit path uses so
                # entirely-NaN historical columns don't blow up the
                # impute/scale pipeline at inference.
                all_nan = comp_model.all_nan_cols_by_stage.get(stage)
                if all_nan is not None:
                    nan_mask = pd.isna(p_vec_raw) & all_nan[None, :]
                    p_vec_raw = pd.DataFrame(p_vec_raw).where(
                        ~pd.DataFrame(nan_mask), 50.0
                    ).values
                p_vec = scl.transform(imp.transform(p_vec_raw))[0]
            except Exception:  # noqa: BLE001
                p_vec = None
        else:
            p_vec = None
        names = name_lookup()
        for _, c in comps_df.head(3).iterrows():
            comp_pid = int(c["player_id"])
            # Find this comp's index in the stage's pool_meta.
            mask = (pool_meta["player_id"] == comp_pid)
            if not mask.any() or p_vec is None:
                continue
            idx = int(pool_meta.index[mask][0])
            c_vec = pool_scaled[idx]
            contribs = []
            for j, feat in enumerate(feat_cols):
                p_val = picked.get(feat)
                c_val = (pool_meta.iloc[idx].get(feat)
                          if feat in pool_meta.columns else None)
                if p_val is None or pd.isna(p_val):
                    continue
                w = comp_model.feature_weights.get(feat, 1.0)
                contribs.append({
                    "feature": feat,
                    "prospect": float(p_val) if not pd.isna(p_val) else None,
                    "comp": (float(c_val) if c_val is not None
                              and not pd.isna(c_val) else None),
                    "z_distance": float(abs(p_vec[j] - c_vec[j])),
                    "weight": float(w),
                })
            feature_breakdown.append({
                "comp_name": names.get(comp_pid, f"id:{comp_pid}"),
                "similarity": float(c.get("similarity", 0.0)),
                "feature_contribs": contribs,
            })

    # Player_data (bio + scouting), same shape as build_card_payload's.
    pl = bundle["player"] if bundle else None
    sg = bundle["scouting"] if bundle else None
    meta = bundle["meta"] if bundle else {}
    player_data = {
        "name": pl.name_full if pl else f"id:{player_id}",
        "position": meta.get("position") or (pl.primary_position if pl else "?"),
        "age": meta.get("age"),
        "org": meta.get("org", ""),
        "level": meta.get("level", ""),
        "draft_year": pl.draft_year if pl else None,
        "country": pl.country if pl else None,
        "height_inches": pl.height_inches if pl else None,
        "weight_lbs": pl.weight_lbs if pl else None,
        "fg_fv": sg.fv if sg else None,
        "school_type": sg.school_type if sg else None,
        "player_type": player_type,
    }

    return {
        "player_data": player_data,
        "feature_rows": rows_sorted.reset_index(drop=True),
        "picked_row": picked,
        "picked_reason": picked_reason,
        "raw_comp": {
            "tier_probs": raw_comp_probs,
            "p_mlber": float(raw_comp.get("p_mlber", 0.0) or 0.0),
            "p_star": float(raw_comp.get("p_star", 0.0) or 0.0),
            "projected_career_war": float(raw_comp.get("projected_career_war", 0.0) or 0.0),
        },
        "gbm_pred": {
            "p_mlber_gbm": (float(gbm_pred["p_mlber_gbm"])
                            if not (isinstance(gbm_pred["p_mlber_gbm"], float)
                                    and pd.isna(gbm_pred["p_mlber_gbm"]))
                            else None),
            "p_star_gbm": (float(gbm_pred["p_star_gbm"])
                            if not (isinstance(gbm_pred["p_star_gbm"], float)
                                    and pd.isna(gbm_pred["p_star_gbm"]))
                            else None),
        },
        "comp_weight": 0.4,
        "post_blend": {
            "p_mlber": float(blended.get("p_mlber", 0.0) or 0.0),
            "p_star": float(blended.get("p_star", 0.0) or 0.0),
            "tier_probs": post_blend_probs,
        },
        "calibration": {
            "level_rank": level_int,
            "level_name": _LEVEL_NAME_BY_RANK.get(level_int, "?"),
            "position_group": picked.get("position_group"),
            "dev_stage": picked.get("dev_stage"),
            "tier_probs_after_platt": platt_only,
        },
        "fv_prior": fv_prior_block,
        "final": {
            "p_mlber": float(final.get("p_mlber", 0.0) or 0.0),
            "p_star": float(final.get("p_star", 0.0) or 0.0),
            "tier_probs": dict(final.get("tier_probs", {})),
            "role_tier": final.get("role_tier"),
        },
        "comps": comps_df,
        "feature_breakdown": feature_breakdown,
    }
