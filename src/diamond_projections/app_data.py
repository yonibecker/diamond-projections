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
ROOKIE_PA_LIMIT = 130
ROOKIE_IP_LIMIT = 50

# Stricter "actual prospect" cutoff — anyone whose MLB time is more than
# a brief debut stint falls off the list. Useful when the user wants to
# exclude even rookie-eligible players who've already had a meaningful
# big-league look.
STRICT_PROSPECT_PA_LIMIT = 50
STRICT_PROSPECT_IP_LIMIT = 20

# "Young player" cap — captures players in their first full MLB season
# but still excludes established MLBers. Roughly: completed first
# season-ish, still has 3+ years of team control. Captures Skenes,
# Langford, Schwellenbach class; excludes Trout / Judge / Soto. This
# is the OUTER bound on the prospects table — players past this cap
# don't enter the pre-built prospects projection at all (database-
# level exclusion, not just a filter — keeps the displayed prospects
# focused on actually-developing players).
YOUNG_PA_LIMIT = 500
YOUNG_IP_LIMIT = 200


def load_mlb_service() -> pd.DataFrame:
    """Per-player MLB-career service: total PAs (hitters) + IPs (pitchers).

    Used to exclude already-established big-leaguers from the
    "actual prospects" view. Standard rookie-eligibility threshold:
    >130 MLB PAs (hitters) or >50 MLB IPs (pitchers) ends prospect status.

    Returns a DataFrame with columns ``player_id``, ``mlb_pa``, ``mlb_ip``.
    Players with no MLB time are NOT in the result (left-join elsewhere
    handles them as 0).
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
    finally:
        sess.close()

    h_df = pd.DataFrame(h_rows, columns=["player_id", "mlb_pa"])
    p_df = pd.DataFrame(p_rows, columns=["player_id", "mlb_ip"])
    out = h_df.merge(p_df, on="player_id", how="outer")
    out["mlb_pa"] = out["mlb_pa"].fillna(0).astype(int)
    out["mlb_ip"] = out["mlb_ip"].fillna(0.0).astype(float)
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


# For foreign-pro vets in their first MLB year(s), the highest
# dev_stage row is typically a thin MLB sample (e.g., Sasaki at 28 IP)
# whose translated rate stats are dominated by small-sample noise. The
# comp model's neighbors at this profile look like flameout MLB
# rookies, dragging the projection toward Bust despite a NPB peak that
# was Elite. Walk back to the most recent stage with substantial
# volume so the headline reflects the player's real signal instead of
# their first-MLB-year struggles. CLAUDE.md limitation #1 fix
# (2026-05-06).
#
# Thresholds tuned so Yamamoto / Imanaga / Senga / Yoshida (MLB IP /
# PA in the hundreds-to-thousands) keep their MLB stage, while Sasaki
# (28 IP at latest, 56 IP at prior) walks back past two thin MLB
# stages to his most recent NPB stage at 111 IP. 100 IP for pitchers
# is roughly half a starter season — enough that small-sample
# sequencing noise has averaged out.
_FOREIGN_PRO_THIN_STAGE_MIN_IP = 100.0
_FOREIGN_PRO_THIN_STAGE_MIN_PA = 400


def _apply_hard_floor_only(likelihood, tier_probs: dict, stats: dict) -> dict:
    """Apply ONLY the Tier 8 hard floor (P(MLBer)=1 when ≥500 PA / 200
    IP AND ≥2 WAR). Skip the soft Bayesian update — used in the
    foreign-pro bypass when the feature row is at NPB (AAA-equiv) and
    the soft update would over-discount the prospect's NPB track
    record on small-sample MLB stats.
    """
    if likelihood is None or not stats or not tier_probs:
        return dict(tier_probs)
    if likelihood.player_type == "hitter":
        n = float(stats.get("mlb_pa", 0) or 0)
        thr = 500
    else:
        n = float(stats.get("mlb_ip", 0) or 0)
        thr = 200
    war = float(stats.get("mlb_war", 0) or 0)
    if n < thr or war < 2.0:
        return dict(tier_probs)
    # Floor fires — zero Bust, renormalize MLBer tiers
    post = dict(tier_probs)
    mlber_mass = sum(v for t, v in post.items() if t != "Bust")
    if mlber_mass > 0:
        post = {t: (0.0 if t == "Bust" else v / mlber_mass)
                for t, v in post.items()}
    else:
        non_bust = [t for t in post if t != "Bust"]
        w_each = 1.0 / len(non_bust) if non_bust else 0.0
        post = {t: (0.0 if t == "Bust" else w_each) for t in post}
    return post


def _pick_projection_row(player_feat: pd.DataFrame) -> pd.Series:
    """Pick a single feature row for one player to feed into the comp
    model. Default is the highest ``dev_stage_rank`` row. For
    ``is_foreign_pro_origin`` players whose latest stage has thin
    sample, walks back to the most recent stage with substantive
    volume — same fallback rule as ``_latest_per_player`` (the bulk
    path), surfaced as a helper so single-player call sites
    (``project_one``, ``build_card_payload``, ``cli.generate_cards``)
    apply the same logic. CLAUDE.md limitation #1 fix.
    """
    if player_feat.empty:
        raise ValueError("empty player_feat")
    is_pitcher = "milbe_fip" in player_feat.columns
    vol_col = "total_ip" if is_pitcher else "total_pa"
    min_thr = (_FOREIGN_PRO_THIN_STAGE_MIN_IP if is_pitcher
               else _FOREIGN_PRO_THIN_STAGE_MIN_PA)
    sorted_g = player_feat.sort_values("dev_stage_rank", ascending=False)
    latest = sorted_g.iloc[0]
    is_fp = bool(float(latest.get("is_foreign_pro_origin", 0) or 0) > 0)
    latest_vol = float(latest.get(vol_col, 0) or 0)
    if not is_fp or latest_vol >= min_thr:
        return latest
    for _, r in sorted_g.iloc[1:].iterrows():
        if (r.get(vol_col, 0) or 0) >= min_thr:
            return r
    return latest  # all stages thin — keep default


def _latest_per_player(feat: pd.DataFrame) -> pd.DataFrame:
    """Pick one feature row per player for projection.

    Default rule: the row at the highest ``dev_stage_rank`` (their
    most mature stage). Modified for ``is_foreign_pro_origin == True``
    players whose latest stage has thin MLB sample (<50 IP / <200 PA):
    walk back to the most recent stage with substantive volume so the
    headline doesn't get hijacked by first-MLB-year small-sample noise.
    Domestic prospects are unchanged — their Draft+5+ stage is a
    catch-all that aggregates their full pro career, so volume is
    rarely thin there.
    """
    if feat.empty:
        return feat

    is_pitcher = "milbe_fip" in feat.columns
    vol_col = "total_ip" if is_pitcher else "total_pa"
    min_thr = (_FOREIGN_PRO_THIN_STAGE_MIN_IP if is_pitcher
               else _FOREIGN_PRO_THIN_STAGE_MIN_PA)

    # Bulk path: idxmax of dev_stage_rank gives the default selection.
    idx = feat.groupby("player_id")["dev_stage_rank"].idxmax()
    default = feat.loc[idx]

    # Identify foreign-pro vets whose default-selected stage is thin.
    if "is_foreign_pro_origin" not in default.columns:
        return default
    fp_thin_mask = (
        (default["is_foreign_pro_origin"].fillna(0).astype(float) > 0)
        & (default[vol_col].fillna(0).astype(float) < min_thr)
    )
    if not fp_thin_mask.any():
        return default

    # Per-player fallback: walk back to the highest-stage row with
    # sufficient volume; if none exists, keep the default.
    fp_pids = set(default.loc[fp_thin_mask, "player_id"].tolist())
    rows = []
    for pid, g in feat[feat["player_id"].isin(fp_pids)].groupby("player_id"):
        sorted_g = g.sort_values("dev_stage_rank", ascending=False)
        chosen = None
        for _, r in sorted_g.iloc[1:].iterrows():  # skip absolute latest (already known thin)
            if (r.get(vol_col, 0) or 0) >= min_thr:
                chosen = r
                break
        if chosen is None:
            chosen = sorted_g.iloc[0]  # all stages thin — keep default
        rows.append(chosen)

    if not rows:
        return default

    # Replace the thin foreign-pro rows in `default` with the chosen
    # earlier-stage rows.
    fp_replacement = pd.DataFrame(rows)
    keep = default[~default["player_id"].isin(fp_pids)]
    return pd.concat([keep, fp_replacement], ignore_index=True)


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


def _calibrated_project(
    comp_model,
    gbm,
    calibrator,
    row: pd.Series,
    *,
    n_comps: int = 30,
    likelihood=None,
    observed_stats: dict | None = None,
) -> dict:
    """Single-player projection with the **same** GBM blend + calibrator
    pipeline that the rendered card uses, so app numbers match the card.

    Mirrors the per-player loop body in ``cli.generate_cards``. The
    three things this does that ``CompModel.project()`` alone does NOT:

    1. Linear blend with the GBM baseline (``comp_weight=0.4``) when a
       GBM model is loaded — lifts hitter/pitcher P(MLBer) AUC by
       0.01-0.03 over comp-only.
    2. Isotonic calibration on the blended tier probs — re-anchors
       P(MLBer) and P(Star) against the empirical 2011-2015 holdout
       so a "70%" headline actually means ~70% of similar comps made it.
       This is the critical step that was missing from
       ``build_prospects_table`` (Drohan ended up at 82% MLBer raw vs
       3% calibrated; without this fix the app and card disagreed).
    3. Tier-8 observed-outcome adjustment when ``likelihood`` and
       ``observed_stats`` are both provided — Bayesian update against
       a per-tier likelihood plus a hard P(MLBer)=1 floor for
       unambiguous MLBers (≥500 PA / 200 IP, ≥2 WAR). Sits last so
       it operates on already-calibrated (and FV-prior-blended)
       probabilities. See ``observed_outcome.py``.
    """
    from diamond_projections.ensemble import predict_ensemble

    # Foreign-pro bypass (CLAUDE.md limitation #1, 2026-05-06): the GBM
    # baseline + per-bucket Platt calibrator are both fit on populations
    # that contain only a handful of foreign-pro NPB-stage examples. For
    # is_foreign_pro_origin prospects projecting from an AAA-equivalent
    # NPB stage, both pipelines extrapolate poorly — we observed Sasaki
    # collapse from raw P(MLBer)=0.48 to 0.002 after the full pipeline
    # despite his top-30 comps being correctly all foreign-pro vets.
    # When this flag is on we use the raw comp output and skip GBM +
    # calibrator. Tier 8 still applies (works on the raw distribution).
    is_foreign_pro = bool(float(row.get("is_foreign_pro_origin", 0) or 0) > 0)
    level_rank_now = row.get("highest_level_rank")
    # LEVEL_RANK in features/milbe is 0-indexed: College=0, Rookie=1,
    # A=2, A+=3, AA=4, AAA=5, MLB=6. Bypass fires for foreign-pro
    # prospects in two cases:
    #   (1) feature row is at AAA-equiv (NPB) or below (level_rank ≤ 5),
    #       or
    #   (2) feature row is at MLB but the OBSERVED mlb volume is thin
    #       AND below the hard-floor threshold (Sugano edge case —
    #       1159 IP at "MLB"-tagged stage that's mostly aggregated
    #       NPB years; observed mlb_ip is only 188 with negative WAR).
    # Sugano's case (2) means his stage selection picks MLB but the
    # actual MLB sample is too thin to trust against his NPB record.
    # CLAUDE.md limitation #1 fix (2026-05-06).
    is_pitcher_obs = (observed_stats is not None
                      and "mlb_ip" in observed_stats)
    if observed_stats:
        if is_pitcher_obs:
            obs_vol = float(observed_stats.get("mlb_ip", 0) or 0)
            obs_thr = 200.0
        else:
            obs_vol = float(observed_stats.get("mlb_pa", 0) or 0)
            obs_thr = 500.0
        obs_war = float(observed_stats.get("mlb_war", 0) or 0)
        mlb_thin = obs_vol < obs_thr and obs_war < 2.0
    else:
        mlb_thin = False

    skip_gbm_and_cal = is_foreign_pro and (
        level_rank_now is None
        or float(level_rank_now) <= 5
        or mlb_thin
    )

    if gbm is not None and not skip_gbm_and_cal:
        proj = predict_ensemble(comp_model, gbm, row, n_comps=n_comps,
                                comp_weight=0.4)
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

    if calibrator is not None and not skip_gbm_and_cal:
        proj["tier_probs"] = calibrator.transform_tier_probs(
            proj["tier_probs"],
            level_rank=level_rank_now,
            fg_fv=row.get("fg_fv"),
            dev_stage=row.get("dev_stage"),
        )

    if likelihood is not None and observed_stats is not None:
        # For foreign-pro vets projecting from an NPB stage, Tier 8's
        # soft Bayesian update is misleading — their MLB volume is
        # small (e.g., Sasaki 84 IP with rough rate stats) and the
        # likelihood update pulls them toward Bust against their
        # actual NPB track record. Only the hard floor should fire
        # (Yamamoto/Imanaga path). When the feature row is at MLB,
        # Tier 8 fires fully as designed.
        if skip_gbm_and_cal:
            # Hard-floor only: zero Bust ONLY if floor thresholds are met.
            proj["tier_probs"] = _apply_hard_floor_only(
                likelihood, proj["tier_probs"], observed_stats,
            )
        else:
            proj["tier_probs"] = likelihood.update_with_hard_floor(
                proj["tier_probs"], observed_stats,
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
    likelihood=_AUTO,
    observed_stats_by_pid: dict[int, dict] | None = _AUTO,
    player_type: str | None = None,
) -> pd.DataFrame:
    """Drop-in replacement for ``model.predict_prospects`` that applies
    the same blend+calibrate steps as the rendered card.

    Tier-8 observed-outcome adjustment is auto-loaded by default. To
    skip the adjustment (e.g. for diagnostics), pass ``likelihood=None``
    explicitly. ``player_type`` is required for the auto-load — it
    selects which likelihood pickle and observed-stats cache to use.
    Callers that pre-fetch can pass both ``likelihood`` and
    ``observed_stats_by_pid`` directly.
    """
    if likelihood is _AUTO or observed_stats_by_pid is _AUTO:
        if player_type is None:
            # Best-effort sniff from the prospects_df. Hitter rows have
            # ``milbe_woba`` populated, pitcher rows have ``milbe_fip``.
            if "milbe_woba" in prospects_df.columns and prospects_df[
                "milbe_woba"
            ].notna().any():
                player_type = "hitter"
            elif "milbe_fip" in prospects_df.columns and prospects_df[
                "milbe_fip"
            ].notna().any():
                player_type = "pitcher"
        if player_type is not None:
            from diamond_projections.observed_outcome import (
                _observed_bat_cache, _observed_pit_cache, load_likelihood,
            )
            if likelihood is _AUTO:
                likelihood = load_likelihood(player_type)
            if observed_stats_by_pid is _AUTO and likelihood is not None:
                sess = Session()
                try:
                    df = (_observed_bat_cache(sess)
                          if player_type == "hitter"
                          else _observed_pit_cache(sess))
                finally:
                    sess.close()
                observed_stats_by_pid = (
                    {} if df.empty else
                    {int(r["player_id"]):
                     {k: (None if pd.isna(v) else float(v))
                      for k, v in r.items() if k != "player_id"}
                     for _, r in df.iterrows()}
                )
    if likelihood is _AUTO:
        likelihood = None
    if observed_stats_by_pid is _AUTO:
        observed_stats_by_pid = None

    rows = []
    for _, row in prospects_df.iterrows():
        pid = int(row["player_id"])
        obs = (observed_stats_by_pid or {}).get(pid) if likelihood else None
        proj = _calibrated_project(comp_model, gbm, calibrator, row,
                                   n_comps=n_comps,
                                   likelihood=likelihood,
                                   observed_stats=obs)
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
    from diamond_projections.observed_outcome import (
        load_likelihood, _observed_bat_cache, _observed_pit_cache,
    )

    h_model = load_comp_model("hitter")
    p_model = load_comp_model("pitcher")
    if h_model is None or p_model is None:
        raise RuntimeError("Comp models missing — run `diamond train-comp-models` first.")

    h_gbm = load_gbm("hitter")
    p_gbm = load_gbm("pitcher")
    h_calibrator = load_calibrator("hitter")
    p_calibrator = load_calibrator("pitcher")
    h_likelihood = load_likelihood("hitter")
    p_likelihood = load_likelihood("pitcher")

    # Pre-fetch observed-MLB stats once per type so the rankings loop
    # is O(1) per prospect (vs N+1 SQL on the per-player path).
    sess = Session()
    try:
        h_obs_df = _observed_bat_cache(sess) if h_likelihood is not None else None
        p_obs_df = _observed_pit_cache(sess) if p_likelihood is not None else None
    finally:
        sess.close()

    def _obs_map(df) -> dict[int, dict]:
        if df is None or df.empty:
            return {}
        return {int(r["player_id"]):
                {k: (None if pd.isna(v) else float(v))
                 for k, v in r.items() if k != "player_id"}
                for _, r in df.iterrows()}

    h_obs_map = _obs_map(h_obs_df)
    p_obs_map = _obs_map(p_obs_df)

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
            likelihood=h_likelihood, observed_stats_by_pid=h_obs_map,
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
            likelihood=p_likelihood, observed_stats_by_pid=p_obs_map,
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

    # Rookie-eligibility flags. Each row is one player_type, so the
    # appropriate limit applies cleanly. Two-way prospects appear once
    # per side and are evaluated independently on each.
    is_hitter = df["player_type"] == "hitter"
    is_pitcher = df["player_type"] == "pitcher"
    df["is_rookie_eligible"] = (
        (is_hitter & (df["mlb_pa"] <= ROOKIE_PA_LIMIT))
        | (is_pitcher & (df["mlb_ip"] <= ROOKIE_IP_LIMIT))
    )
    df["is_strict_prospect"] = (
        (is_hitter & (df["mlb_pa"] <= STRICT_PROSPECT_PA_LIMIT))
        | (is_pitcher & (df["mlb_ip"] <= STRICT_PROSPECT_IP_LIMIT))
    )
    df["is_young_player"] = (
        (is_hitter & (df["mlb_pa"] <= YOUNG_PA_LIMIT))
        | (is_pitcher & (df["mlb_ip"] <= YOUNG_IP_LIMIT))
    )

    # Outer cap — established MLBers (career PA > YOUNG_PA_LIMIT or
    # IP > YOUNG_IP_LIMIT) don't enter the prospects database at all.
    # The comp pool is unaffected (Trout / Judge / Scherzer / Kershaw
    # are still in the historical pool — that's where they belong).
    df = df[df["is_young_player"]].copy()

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


def save_prebuilt_prospects(df: pd.DataFrame) -> None:
    """Persist ``df`` into the SQLite DB as ``cached_prospects_table``.
    Replaces any existing rows. Columns are written as-is (mixed
    int/float/str/bool); pandas' to_sql handles serialization."""
    from diamond_projections.db import engine
    df.to_sql(_PREBUILT_TABLE, engine, if_exists="replace", index=False)


def load_prebuilt_prospects() -> pd.DataFrame | None:
    """Read the prebuilt prospects table if present, else return None.
    Caller should fall back to ``build_prospects_table`` on None."""
    from diamond_projections.db import engine
    from sqlalchemy import inspect
    try:
        if not inspect(engine).has_table(_PREBUILT_TABLE):
            return None
        df = pd.read_sql(f"SELECT * FROM {_PREBUILT_TABLE}", engine)
        return df if not df.empty else None
    except Exception as e:  # noqa: BLE001
        logger.warning("load_prebuilt_prospects failed: %s", e)
        return None


try:
    import streamlit as _st

    @_st.cache_data(show_spinner="Loading prospects…")
    def load_prospects_cached() -> pd.DataFrame:
        """Streamlit-cached prospect loader. Tries the prebuilt
        ``cached_prospects_table`` first (fast); falls back to a live
        ``build_prospects_table`` call when the prebuilt is missing
        (dev-only path).

        ``build_prospects_table`` projects every player through the
        full comp-model + GBM + calibrator + Tier 8 stack and is slow
        (~3 min for 9000 prospects on a single vCPU). The prebuilt
        path is populated by ``cli prebuild-prospects`` during the
        offseason refresh.
        """
        prebuilt = load_prebuilt_prospects()
        if prebuilt is not None:
            return prebuilt
        return build_prospects_table()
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
    from diamond_projections.observed_outcome import (
        get_observed_stats, load_likelihood,
    )

    feats = load_player_trajectory(int(player_id), player_type)
    if feats.empty:
        return None
    row = _pick_projection_row(feats)
    model: CompModel | None = load_comp_model(player_type)
    if model is None:
        raise RuntimeError("Comp models missing — run `diamond train-comp-models` first.")

    gbm = load_gbm(player_type)
    calibrator = load_calibrator(player_type)
    likelihood = load_likelihood(player_type)
    obs = None
    if likelihood is not None:
        sess = Session()
        try:
            obs = get_observed_stats(sess, int(player_id), player_type)
        finally:
            sess.close()
    proj = _calibrated_project(
        model, gbm, calibrator, row, n_comps=n_comps,
        likelihood=likelihood, observed_stats=obs,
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
    from diamond_projections.model import build_odds_history, headline as headline_fn
    from diamond_projections.observed_outcome import (
        get_observed_stats, load_likelihood,
    )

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
    likelihood = load_likelihood(player_type)
    obs = None
    if likelihood is not None:
        sess_local = Session()
        try:
            obs = get_observed_stats(sess_local, int(player_id), player_type)
        finally:
            sess_local.close()

    # Shared blend+calibrate path (same one the app's prospects table uses)
    proj = _calibrated_project(
        model, gbm, calibrator, row, n_comps=n_comps,
        likelihood=likelihood, observed_stats=obs,
    )

    hl, hl_tier = headline_fn(proj["tier_probs"])

    # Odds history (calibrate per stage). Tier-8 is applied ONLY at the
    # latest stage — earlier stages reflect "what we'd have predicted
    # at that point in time" and weren't subject to current-day MLB
    # rate-stat evidence.
    history = build_odds_history(model, feats, int(player_id), n_comps=n_comps)
    if calibrator is not None and history:
        _TIER_KEY = {
            "Elite": "p_elite", "All-Star": "p_allstar",
            "Starter": "p_starter", "Platoon-Bench": "p_platoon",
            "Bust": "p_bust",
        }
        stage_level = {
            r["dev_stage"]: r.get("highest_level_rank")
            for _, r in feats[feats["player_id"] == int(player_id)].iterrows()
        }
        # FV is a player-level attribute, constant across stages.
        fg_fv = row.get("fg_fv")
        latest_stage = row.get("dev_stage")
        cal_history = []
        for entry in history:
            entry_probs = {t: entry.get(_TIER_KEY[t], 0) or 0 for t in _TIER_KEY}
            cal_probs = calibrator.transform_tier_probs(
                entry_probs,
                level_rank=stage_level.get(entry.get("dev_stage")),
                fg_fv=fg_fv,
                dev_stage=entry.get("dev_stage"),
            )
            if (likelihood is not None and obs is not None
                    and entry.get("dev_stage") == latest_stage):
                cal_probs = likelihood.update_with_hard_floor(cal_probs, obs)
            new_entry = dict(entry)
            for t, k in _TIER_KEY.items():
                new_entry[k] = cal_probs[t]
            cal_history.append(new_entry)
        history = cal_history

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
        "is_two_way": bool(row.get("is_two_way", False)),
        # True iff this player has any NPB/KBO/CPBL/LMB row in
        # international_seasons. Used by the card badge to flag
        # foreign-pro veterans precisely (not the country+no-draft
        # heuristic that mis-tagged Japanese amateurs).
        "is_foreign_pro_origin": bool(row.get("is_foreign_pro_origin", False)),
        # Sample-quality / coverage fields used by the card badges
        # (Tier 6C #15): "No FV grade", "Foreign-pro veteran",
        # "MLB-only sample". Surfaced separately from the projection
        # because they describe the prospect's *data*, not their
        # outcome distribution.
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


def render_card_to_path(player_id: int, player_type: str,
                        out_dir: Path | None = None) -> Path | None:
    """Build the payload + render the portrait card. Returns the PNG path."""
    from diamond_projections.cards import render_prospect_card
    from diamond_projections.config import MODEL_VERSION

    payload = build_card_payload(player_id, player_type)
    if payload is None:
        return None

    out_dir = out_dir or (Path(DATA_DIR) / "cards")
    safe = payload["player_data"]["name"].replace(" ", "_").replace("/", "_").lower()
    output_path = out_dir / f"{safe}.png"

    return render_prospect_card(
        player_data=payload["player_data"],
        projection=payload["projection"],
        odds_history=payload["history"],
        production=payload["production"],
        comps=payload["comps"],
        output_path=output_path,
        model_version=MODEL_VERSION,
        card_format="portrait",
    )
