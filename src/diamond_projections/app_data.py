"""Prospect population and the per-player lookups the snapshot shares.

``prospect_population`` picks the players the prospect model projects:
everyone with a recent minor-league feature row who is still young and
not an established big-leaguer. It used to be the side effect of
``build_prospects_table``, which also ran the retired tier model (comp →
GBM → Platt → FV prior) on every row; the snapshot only ever read the
rows, ``player_type`` and ``latest_age``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select

from diamond_projections.config import DATA_DIR
from diamond_projections.db import Session
from diamond_projections.models import Player, Season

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
    from diamond_projections.models import (
        BattingStats, PitchingStats, Season,
    )

    sess = Session()
    try:
        h_rows = sess.execute(
            select(Season.player_id, func.sum(BattingStats.pa).label("mlb_pa"))
            .join(Season.batting)
            .where(Season.level == "MLB")
            .group_by(Season.player_id)
        ).all()
        p_rows = sess.execute(
            select(Season.player_id, func.sum(PitchingStats.ip).label("mlb_ip"))
            .join(Season.pitching)
            .where(Season.level == "MLB")
            .group_by(Season.player_id)
        ).all()
        debut_rows = sess.execute(
            select(Season.player_id,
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



def eligibility_flags(df: pd.DataFrame, cur_year: int) -> pd.DataFrame:
    """Add ``is_rookie_eligible``, ``is_young_player`` and ``is_graduated_mlb``.

    Needs ``player_type``, ``mlb_pa``, ``mlb_ip``, ``mlb_debut_year`` and
    ``latest_age``.

    - Rookie-eligible: BOTH MLB PA and MLB IP under the rookie cap, whatever
      the player type, so a hitter-turned-pitcher (Tyler Naquin) with 2,000
      career PA isn't rookie-eligible.
    - Young: rookie-eligible OR pre-arb by years since debut, AND under the
      age cap in both branches (keeps out a 39-year-old career minor leaguer
      with a brief call-up).
    - Graduated MLB: past rookie status AND (at the age cap OR debuted more
      than ``YOUNG_SERVICE_YEARS`` ago).
    """
    df = df.copy()
    since_debut = (cur_year - df["mlb_debut_year"]).clip(lower=0).fillna(0)
    df["is_rookie_eligible"] = (
        (df["mlb_pa"] <= ROOKIE_PA_LIMIT) & (df["mlb_ip"] <= ROOKIE_IP_LIMIT))
    df["is_young_player"] = (
        (df["is_rookie_eligible"] | (since_debut <= YOUNG_SERVICE_YEARS))
        & (df["latest_age"].fillna(99) <= YOUNG_AGE_CAP))
    past_rookie = (((df["player_type"] == "hitter") & (df["mlb_pa"] > ROOKIE_PA_LIMIT))
                   | ((df["player_type"] == "pitcher") & (df["mlb_ip"] > ROOKIE_IP_LIMIT)))
    df["is_graduated_mlb"] = past_rookie & (
        (df["latest_age"].fillna(0) >= YOUNG_AGE_CAP) | (since_debut > YOUNG_SERVICE_YEARS))
    return df


def prospect_population(hitters: pd.DataFrame, pitchers: pd.DataFrame, *,
                        prospect_window: int = PROSPECT_WINDOW_YEARS) -> pd.DataFrame:
    """One row per prospect: ``player_id``, ``player_type``, ``latest_age``.

    From the feature tables: each player's projection row
    (``_latest_per_player``) in the last ``prospect_window`` seasons, one side
    per player, then kept only if young and not graduated
    (``eligibility_flags``).
    """
    cur_year = int(max(hitters["year"].max() if not hitters.empty else 0,
                       pitchers["year"].max() if not pitchers.empty else 0))
    cutoff = cur_year - prospect_window

    h_lat = _latest_per_player(hitters)
    h_lat = h_lat[h_lat["year"] >= cutoff]
    # Pitchers who batted (the NL pitcher-hitting era) get a hitter feature
    # row from those PA; they aren't hitter prospects.
    if "position" in h_lat.columns:
        h_lat = h_lat[h_lat["position"].fillna("").astype(str).str.upper() != "P"]
    p_lat = _latest_per_player(pitchers)
    p_lat = p_lat[p_lat["year"] >= cutoff]
    # And a position player who threw an emergency inning isn't a pitcher
    # prospect.
    if "position" in p_lat.columns:
        p_lat = p_lat[p_lat["position"].fillna("P").astype(str).str.upper().isin(
            ["P", "RHP", "LHP", "SP", "RP", ""])]
    # Still on both sides (a two-way amateur): keep the side with more
    # volume, 1 IP counted as 3 PA.
    h_vol = h_lat.groupby("player_id")["total_pa"].sum()
    p_vol = p_lat.groupby("player_id")["total_ip"].sum()
    both = h_vol.index.intersection(p_vol.index)
    keep_hitter = h_vol[both] >= p_vol[both] * 3
    p_lat = p_lat[~p_lat["player_id"].isin(keep_hitter.index[keep_hitter])]
    h_lat = h_lat[~h_lat["player_id"].isin(keep_hitter.index[~keep_hitter])]

    df = pd.concat([h_lat[["player_id"]].assign(player_type="hitter"),
                    p_lat[["player_id"]].assign(player_type="pitcher")],
                   ignore_index=True)
    df["player_id"] = df["player_id"].astype(int)
    df = df.merge(load_player_meta()[["player_id", "latest_age"]], on="player_id", how="left")
    df = df.merge(load_mlb_service(), on="player_id", how="left")
    df["mlb_pa"] = df["mlb_pa"].fillna(0).astype(int)
    df["mlb_ip"] = df["mlb_ip"].fillna(0.0).astype(float)
    df = eligibility_flags(df, cur_year)
    df = df[df["is_young_player"] & ~df["is_graduated_mlb"]]
    return df[["player_id", "player_type", "latest_age"]].reset_index(drop=True)
