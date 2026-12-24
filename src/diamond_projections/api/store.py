"""Read-only queries over the projection snapshot tables.

Everything here reads only ``projection_snapshots``, ``player_projections``,
``player_trajectory_points`` and ``player_comps`` for the snapshot whose
``is_current`` is true, so the server is unchanged when Phase 2 starts
writing real snapshots.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Engine, and_, asc, create_engine, desc, func, inspect, or_, select
from sqlalchemy.orm import Session

from diamond_projections.api.labels import (
    CONTRACT_LABEL,
    CONTRACTS,
    ORG_NAMES,
    PITCHER_POSITIONS,
    POSITIONS,
    STATUS_LABEL,
    STATUSES,
    fold,
    headshot_url,
    org_logo_url,
)
from diamond_projections.models import (
    PlayerComp,
    PlayerProjection,
    PlayerProjectionHistory,
    PlayerStatLines,
    PlayerTrajectoryPoint,
    ProjectionSnapshot,
)

PP = PlayerProjection

# RankingRow keys, in contract order. Rows are cut from ``detail_json``.
ROW_KEYS = [
    "id",
    "name",
    "position",
    "player_type",
    "age",
    "org",
    "level",
    "status",
    "contract_status",
    "service_time",
    "ranks",
    "rank_delta",
    "roc_war",
    "war_3yr",
    "surplus_m",
    "model_source",
]

# sort key -> (mean column, rank_delta column)
SORT_COLUMNS = {
    "roc_war": (PP.roc_mean, PP.rank_delta_roc),
    "war_3yr": (PP.war3_mean, PP.rank_delta_war3),
    "surplus": (PP.surplus_mean, PP.rank_delta_surplus),
}


class NoSnapshotError(RuntimeError):
    pass


def readonly_engine(db_path: str | Path) -> Engine:
    """SQLite engine opened with ``mode=ro`` so the API can never write."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"projection DB not found: {path}")
    return create_engine(
        f"sqlite:///file:{path}?mode=ro&uri=true",
        connect_args={"check_same_thread": False},
    )


@dataclass
class Snapshot:
    id: int
    model_version: str
    as_of_date: str
    generated_at: str
    meta: dict


def current_snapshot(s: Session) -> Snapshot:
    snap = s.execute(
        select(ProjectionSnapshot)
        .where(ProjectionSnapshot.is_current.is_(True))
        .order_by(ProjectionSnapshot.id.desc())
    ).scalars().first()
    if snap is None:
        raise NoSnapshotError("no current projection snapshot")
    return Snapshot(
        id=snap.id,
        model_version=snap.model_version,
        as_of_date=snap.as_of_date.isoformat(),
        generated_at=snap.generated_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        meta=json.loads(snap.meta_json),
    )


@dataclass
class RankingsFilter:
    position: list[str] = field(default_factory=list)
    player_type: str | None = None
    age_min: float | None = None
    age_max: float | None = None
    org: list[str] = field(default_factory=list)
    status: list[str] = field(default_factory=list)
    service_min: float | None = None
    service_max: float | None = None
    contract: list[str] = field(default_factory=list)
    q: str | None = None


def _conditions(snapshot_id: int, f: RankingsFilter) -> list:
    conds = [PP.snapshot_id == snapshot_id]
    if f.position:
        positions = set(f.position)
        if positions & {"DH", "SP"}:
            positions.add("TWP")  # two-way players also match DH and SP
        conds.append(PP.position.in_(sorted(positions)))
    if f.player_type:
        conds.append(or_(PP.player_type == f.player_type, PP.position == "TWP"))
    if f.age_min is not None:
        conds.append(PP.age >= f.age_min)
    if f.age_max is not None:
        conds.append(PP.age <= f.age_max)
    if f.org:
        orgs = [o for o in f.org if o != "FA"]
        org_conds = [PP.org.in_(orgs)] if orgs else []
        if "FA" in f.org:
            org_conds.append(PP.org.is_(None))
        conds.append(or_(*org_conds))
    if f.status:
        conds.append(PP.status.in_(f.status))
    if f.contract:
        conds.append(PP.contract_status.in_(f.contract))
    if f.service_min is not None:
        conds.append(PP.service_decimal >= f.service_min)
    if f.service_max is not None:
        conds.append(PP.service_decimal <= f.service_max)
    if f.q:
        needle = fold(f.q.strip())
        if needle:
            conds.append(PP.name_search.contains(needle, autoescape=True))
    return conds


def rankings(
    s: Session, snapshot_id: int, f: RankingsFilter, sort: str, order: str, limit: int, offset: int
) -> tuple[list[dict], int]:
    conds = and_(*_conditions(snapshot_id, f))
    total = s.execute(select(func.count()).select_from(PP).where(conds)).scalar_one()
    metric, delta_col = SORT_COLUMNS[sort]
    direction = desc if order == "desc" else asc
    rows = s.execute(
        select(PP.detail_json, delta_col)
        .where(conds)
        .order_by(direction(metric), direction(PP.roc_mean), asc(PP.player_key))
        .limit(limit)
        .offset(offset)
    ).all()
    items = []
    for detail_json, delta in rows:
        detail = json.loads(detail_json)
        row = {k: detail[k] for k in ROW_KEYS}
        row["rank_delta"] = delta  # delta under the active sort
        items.append(_with_images(row))
    return items, total


def _with_images(d: dict) -> dict:
    """Image URLs are derived from the id and org, not stored in the snapshot."""
    d["headshot_url"] = headshot_url(d.get("id"))
    d["org_logo_url"] = org_logo_url(d.get("org"))
    return d


def player_detail(s: Session, snapshot_id: int, player_key: str) -> dict | None:
    raw = s.execute(
        select(PP.detail_json).where(PP.snapshot_id == snapshot_id, PP.player_key == player_key)
    ).scalar_one_or_none()
    return None if raw is None else _with_images(json.loads(raw))


def _projection(s: Session, snapshot_id: int, player_key: str):
    return s.execute(
        select(PP.model_source, PP.mlb_model_weight, PP.comps_k).where(
            PP.snapshot_id == snapshot_id, PP.player_key == player_key
        )
    ).first()


def player_exists(s: Session, snapshot_id: int, player_key: str) -> bool:
    return _projection(s, snapshot_id, player_key) is not None


def trajectory(s: Session, snapshot_id: int, player_key: str) -> dict:
    T = PlayerTrajectoryPoint
    points = s.execute(
        select(T)
        .where(T.snapshot_id == snapshot_id, T.player_key == player_key)
        .order_by(T.season)
    ).scalars().all()
    past = [
        {"season": p.season, "age": p.age, "war": p.war, "pa": p.pa, "ip": p.ip}
        for p in points
        if p.kind == "past"
    ]
    projected = [
        {
            "season": p.season,
            "age": p.age,
            "p10": p.p10,
            "p50": p.p50,
            "p90": p.p90,
            "mean": p.mean,
            "p_active": p.p_active,
        }
        for p in points
        if p.kind == "projected"
    ]
    return {"player_id": player_key, "past": past, "projected": projected}


def comps(s: Session, snapshot_id: int, player_key: str, limit: int) -> dict | None:
    proj = _projection(s, snapshot_id, player_key)
    if proj is None:
        return None
    model_source, mlb_weight, k = proj
    # Blend players list the comps of whichever model carries more weight; ties go to mlb.
    if model_source == "blend":
        model_source = "mlb" if mlb_weight >= 0.5 else "prospect"
    C = PlayerComp
    rows = s.execute(
        select(C)
        .where(C.snapshot_id == snapshot_id, C.player_key == player_key)
        .order_by(desc(C.similarity), asc(C.rank))
        .limit(limit)
    ).scalars().all()
    return {
        "player_id": player_key,
        "model_source": model_source,
        "k": k,
        "comps": [
            {
                "comp_id": c.comp_key,
                "name": c.name,
                "debut_season": c.debut_season,
                "final_season": c.final_season,
                "match_age": c.match_age,
                "match_season": c.match_season,
                "outcome_war": c.outcome_war,
                "outcome_censored": bool(c.outcome_censored),
                "similarity": c.similarity,
                "weight": c.weight,
            }
            for c in rows
        ],
    }


def _counts(s: Session, snapshot_id: int, col) -> dict:
    return dict(
        s.execute(
            select(col, func.count()).where(PP.snapshot_id == snapshot_id).group_by(col)
        ).all()
    )


def filters(s: Session, snapshot_id: int) -> dict:
    pos = _counts(s, snapshot_id, PP.position)
    org = _counts(s, snapshot_id, PP.org)
    status = _counts(s, snapshot_id, PP.status)
    contract = _counts(s, snapshot_id, PP.contract_status)
    age_min, age_max, svc_min, svc_max = s.execute(
        select(
            func.min(PP.age), func.max(PP.age), func.min(PP.service_decimal), func.max(PP.service_decimal)
        ).where(PP.snapshot_id == snapshot_id)
    ).one()
    orgs = sorted(
        (
            {"value": v, "label": ORG_NAMES.get(v, v), "count": n}
            for v, n in org.items()
            if v is not None
        ),
        key=lambda o: o["label"],
    )
    if None in org:
        orgs.append({"value": "FA", "label": "Free agent", "count": org[None]})
    return {
        "positions": [
            {
                "value": p,
                "label": p,
                "count": pos[p],
                "player_type": "pitcher" if p in PITCHER_POSITIONS else "hitter",
            }
            for p in POSITIONS
            if pos.get(p, 0) > 0
        ],
        "orgs": orgs,
        "statuses": [
            {"value": v, "label": STATUS_LABEL[v], "count": status.get(v, 0)} for v in STATUSES
        ],
        "contract_statuses": [
            {"value": v, "label": CONTRACT_LABEL[v], "count": contract.get(v, 0)}
            for v in CONTRACTS
        ],
        "age": {"min": age_min or 0, "max": age_max or 0},
        "service": {"min": svc_min or 0, "max": svc_max or 0},
    }


def meta(s: Session, snap: Snapshot) -> dict:
    status = _counts(s, snap.id, PP.status)
    m = snap.meta
    sources = m.get("data_sources") or []  # snapshots before 2026-11-12 lack it
    return {
        "api_version": "v1",
        "model_version": snap.model_version,
        "as_of_date": snap.as_of_date,
        "generated_at": snap.generated_at,
        "war_dollar_rate_m": m.get("war_dollar_rate_m", 8.0),
        "pool": m["pool"],
        "population": {
            "total": sum(status.values()),
            "prospect": status.get("prospect", 0),
            "mlb": status.get("mlb", 0),
            "vet": status.get("vet", 0),
        },
        "validation": m.get("validation", []),
        "is_fixture": bool(m.get("is_fixture", False)),
        "data_updated_at": max((d["updated_at"] for d in sources if d.get("updated_at")),
                               default=None),
        "data_sources": sources,
        "season_progress": m.get("season_progress"),
    }


def draft_picks(snap: Snapshot) -> dict:
    """Surplus value of a draft pick by slot, as ``build-snapshot`` wrote it
    (``pick_value.pick_values``). Snapshots before 2026-12-07 have none."""
    return snap.meta.get("draft_picks") or {
        "drafts": None, "bonus_drafts": None, "data_through": None, "items": []}


# ---------------------------------------------------------------------------
# Teams
# ---------------------------------------------------------------------------

WAR_RATE_M = 8.0  # $M per WAR, as in value.DOLLARS_PER_WAR

# Contract statuses on a club's projected MLB roster (40-man players under
# control); minor-league signees and free agents are not.
ROSTER_CONTRACTS = ("pre_arb", "arb", "guaranteed")
FARM_SIZE = 30  # a club's "top prospects": the 30 best by RoC mean
PAYROLL_YEARS = 5
# Seasons whose cost the club pays: controlled years plus option buyouts.
# Non-tenders and opt-outs end control and cost nothing.
PAID_DECISIONS = ("guaranteed", "controlled", "exercised", "stays", "declined")
# Competitive balance tax thresholds, $M (2026; the CBA expires Dec 2026, so
# later seasons carry these forward until a new one sets them).
CBT_THRESHOLDS_M = [244.0, 264.0, 284.0, 304.0]
# A non-tender candidate's expected arb salary is at least this share of his
# expected value next season (or the surplus model already non-tenders him).
NON_TENDER_COST_SHARE = 0.8
RULE5_LIST = 25
FA_CONTRACT_YEARS = 6


def _round(x: float, nd: int = 1) -> float:
    """Half-up rounding, matching ``Math.round`` in the fixture backend
    (Python's ``round`` is banker's rounding)."""
    f = 10 ** nd
    return math.floor(float(x) * f + 0.5) / f


def _r1(x: float) -> float:
    return _round(x, 1)


def _next_season_means(s: Session, snapshot_id: int, keys: list[str]) -> tuple[int | None, dict]:
    """(first projected season, {player_key: that season's mean WAR})."""
    T = PlayerTrajectoryPoint
    first = s.execute(select(func.min(T.season)).where(
        T.snapshot_id == snapshot_id, T.kind == "projected")).scalar()
    if first is None or not keys:
        return first, {}
    rows = s.execute(select(T.player_key, T.mean).where(
        T.snapshot_id == snapshot_id, T.kind == "projected", T.season == first,
        T.player_key.in_(keys))).all()
    return first, {k: (m or 0.0) for k, m in rows}


def _decision_season(s: Session, snapshot_id: int, first: int | None) -> int | None:
    """The season the next tender / option / Rule 5 decisions are about: the
    first projected one, or the one after it while that season is being
    played (its decisions were made last winter)."""
    if first is None:
        return None
    m = s.execute(select(ProjectionSnapshot.meta_json).where(
        ProjectionSnapshot.id == snapshot_id)).scalar()
    return first + 1 if m and json.loads(m).get("season_progress") else first


def _org_rows(s: Session, snapshot_id: int, org: str | None = None) -> list[dict]:
    q = select(PP.detail_json).where(PP.snapshot_id == snapshot_id, PP.org.is_not(None))
    if org is not None:
        q = q.where(PP.org == org)
    return [json.loads(d) for (d,) in s.execute(q).all()]


def _seasons(p: dict) -> list[dict]:
    return (p.get("surplus") or {}).get("by_season") or []


def _payroll(players: list[dict], first: int | None) -> list[dict]:
    """Expected salary and luxury-tax charge per season, summed over players."""
    if first is None:
        return []
    out = []
    for season in range(first, first + PAYROLL_YEARS):
        cost = cbt = 0.0
        for p in players:
            for b in _seasons(p):
                if b["season"] == season and b["decision"] in PAID_DECISIONS:
                    # full_cost_m: a season underway, whose cost_m is what's left.
                    cost += b.get("full_cost_m", b["cost_m"])
                    cbt += b.get("cbt_m", b["cost_m"])
        out.append({"season": season, "cost_m": _r1(cost), "cbt_m": _r1(cbt)})
    return out


def _by_position(roster: list[dict], war_next: dict) -> dict:
    out: dict[str, float] = {}
    for p in roster:
        out[p["position"]] = out.get(p["position"], 0.0) + war_next.get(p["id"], 0.0)
    return {k: _r1(v) for k, v in sorted(out.items())}


def _summary(org: str, players: list[dict], war_next: dict, first: int | None = None) -> dict:
    players = sorted(players, key=lambda p: p["id"])  # fixed summation order (parity)
    roster = [p for p in players if p["contract_status"] in ROSTER_CONTRACTS]
    farm = _farm(players)
    top = farm[0] if farm else None
    return {
        "org": org,
        "name": ORG_NAMES.get(org, org),
        "logo_url": org_logo_url(org),
        "players": len(players),
        "roster_count": len(roster),
        "roster_war_next": _r1(sum(war_next.get(p["id"], 0.0) for p in roster)),
        "roster_war_3yr": _r1(sum(p["war_3yr"]["mean"] for p in roster)),
        "surplus_m": _r1(sum(p["surplus_m"]["mean"] for p in players)),
        "farm_roc_war": _r1(sum(p["roc_war"]["mean"] for p in farm)),
        "farm_surplus_m": _r1(sum(p["surplus_m"]["mean"] for p in farm)),
        "top_prospect": None if top is None else {
            "id": top["id"], "name": top["name"], "roc_war_mean": top["roc_war"]["mean"]},
        "war_next_by_pos": _by_position(roster, war_next),
        "payroll": _payroll(players, first),
        # Null when the snapshot has no 40-man data (before 2026-12-07).
        "forty_man_count": (sum(1 for p in players if _on_40_man(p))
                            if any(p.get("options") is not None for p in players) else None),
    }


def _farm(players: list[dict]) -> list[dict]:
    pros = [p for p in players if p["status"] == "prospect"]
    pros.sort(key=lambda p: (-p["roc_war"]["mean"], p["id"]))
    return pros[:FARM_SIZE]


def teams(s: Session, snapshot_id: int) -> dict:
    rows = _org_rows(s, snapshot_id)
    by_org: dict[str, list[dict]] = {}
    for p in rows:
        by_org.setdefault(p["org"], []).append(p)
    roster_keys = [p["id"] for p in rows if p["contract_status"] in ROSTER_CONTRACTS]
    season, war_next = _next_season_means(s, snapshot_id, roster_keys)
    items = [_summary(o, ps, war_next, season) for o, ps in by_org.items()]
    items.sort(key=lambda t: t["name"])
    return {"next_season": season, "cbt_thresholds_m": CBT_THRESHOLDS_M, "items": items}


def _row(p: dict) -> dict:
    return _with_images({k: p[k] for k in ROW_KEYS})


def team(s: Session, snapshot_id: int, org: str) -> dict | None:
    players = _org_rows(s, snapshot_id, org)
    if not players:
        return None
    season, war_next = _next_season_means(s, snapshot_id, [p["id"] for p in players])
    roster = [p for p in players if p["contract_status"] in ROSTER_CONTRACTS]
    roster.sort(key=lambda p: (-war_next.get(p["id"], 0.0), -p["roc_war"]["mean"], p["id"]))
    decide = _decision_season(s, snapshot_id, season)
    return {
        "next_season": season,
        "decision_season": decide,
        "cbt_thresholds_m": CBT_THRESHOLDS_M,
        "summary": _summary(org, players, war_next, season),
        "roster": [{**_row(p), "war_next": _round(war_next.get(p["id"], 0.0), 2)} for p in roster],
        "prospects": [_row(p) for p in _farm(players)],
        "non_tender": _non_tender(roster, decide),
        "rule5": _rule5(players, decide),
        "payroll_rows": _payroll_rows(players, season),
        "forty_man": _forty_man(players, war_next),
    }


def _forty_man(players: list[dict], war_next: dict) -> list[dict]:
    """The 40-man roster with options: out of options first (they can't be
    sent down without waivers), then fewest left; players who must consent
    to an option (5+ years of service) last."""
    rows = [p for p in players if (p.get("options") or {}).get("on_40man")]

    def key(p):
        o = p["options"]
        return (o["left"] if o["optionable"] else 9, -war_next.get(p["id"], 0.0), p["id"])

    rows.sort(key=key)
    return [{**_row(p), "war_next": _round(war_next.get(p["id"], 0.0), 2), "options": p["options"]}
            for p in rows]


def _first_row(p: dict, season: int | None) -> dict | None:
    return next((b for b in _seasons(p) if b["season"] == season), None)


def _close_arb_call(b: dict) -> bool:
    """An arb season the model non-tenders, or whose expected salary is close
    to or above its expected value (shared by the team page and /decisions)."""
    thin = b["value_m"] <= 0 or b["cost_m"] >= NON_TENDER_COST_SHARE * b["value_m"]
    return b["decision"] == "non-tendered" or thin


def _non_tender(roster: list[dict], season: int | None) -> list[dict]:
    """Arb-eligible players next season whose expected salary is close to or
    above their expected value."""
    out = []
    for p in roster:
        b = _first_row(p, season)
        if b is None or b["status"] != "arb":
            continue
        if _close_arb_call(b):
            out.append({**_row(p), "next": {k: b[k] for k in ("war", "value_m", "cost_m", "decision")}})
    out.sort(key=lambda r: (r["next"]["value_m"] - r["next"]["cost_m"], r["id"]))
    return out


def _rule5(players: list[dict], season: int | None) -> list[dict]:
    """Players off the 40-man roster who are Rule 5 eligible this December
    (the one before ``season``), best first."""
    if season is None:
        return []
    draft = season - 1
    out = [p for p in players if p["contract_status"] == "minor_league" and not _on_40_man(p)
           and p.get("rule5_eligible_season") is not None and p["rule5_eligible_season"] <= draft]
    out.sort(key=lambda p: (-p["roc_war"]["mean"], p["id"]))
    return [{**_row(p), "rule5_eligible_season": p["rule5_eligible_season"],
             "newly_eligible": p["rule5_eligible_season"] == draft} for p in out[:RULE5_LIST]]


def _on_40_man(p: dict) -> bool:
    """The StatsAPI 40-man roster when the snapshot has it (``options``).
    Older snapshots: saved payroll pages list only part of a 40-man roster,
    so also treat anyone with MLB service time, or whose latest move added
    him to the 40-man, as protected."""
    if p.get("options") is not None:
        return bool(p["options"]["on_40man"])
    if (p.get("service_time") or {}).get("decimal", 0) > 0 or p.get("level") == "MLB":
        return True
    move = ((p.get("latest_move") or {}).get("description") or "").lower()
    return "selected the contract" in move or "40-man" in move


def _payroll_rows(players: list[dict], season: int | None) -> list[dict]:
    """Per-player expected cost by season for everyone with a paid season."""
    if season is None:
        return []
    years = range(season, season + PAYROLL_YEARS)
    rows = []
    for p in players:
        cells = {}
        for b in _seasons(p):
            if b["season"] in years and b["decision"] in PAID_DECISIONS:
                cells[str(b["season"])] = {"cost_m": b.get("full_cost_m", b["cost_m"]), "cbt_m": b.get("cbt_m", b["cost_m"]),
                                           "status": b["status"], "decision": b["decision"]}
        if cells:
            rows.append({"id": p["id"], "name": p["name"], "position": p["position"],
                         "contract_status": p["contract_status"], "seasons": cells})
    first = str(season)
    rows.sort(key=lambda r: (-(r["seasons"].get(first) or {}).get("cost_m", 0.0), r["id"]))
    return rows


# "2028 club option $25.0M ($10.0M buyout)", "2030 opt-out" (contract.options).
_OPTION_RE = re.compile(
    r"^(\d{4}) (club|player|mutual|vesting) option(?: \$([\d.]+)M)?(?: \(\$([\d.]+)M buyout\))?$")
_OPT_OUT_RE = re.compile(r"^(\d{4}) opt-out$")


def decision_rows(players: list[dict], season: int | None) -> list[dict]:
    """Contract decisions league-wide: every remaining club / player / mutual /
    vesting option and opt-out, plus next season's arbitration players the
    model non-tenders or who are close to it (``_non_tender``'s rule).

    ``call`` is the surplus model's decision for that season (on mean WAR):
    exercised / declined / moot for options, stays / walks for opt-outs, controlled /
    non-tendered for arb. ``margin_m`` is how far the call is from flipping,
    from the deciding side's view: value − salary for club, vesting and
    mutual options and arb (the club decides), salary − value for player
    options and opt-outs (the player decides)."""
    if season is None:
        return []
    out = []
    for p in sorted(players, key=lambda x: x["id"]):
        # A walk leaves an "opted-out" row with value and cost 0; treat it as no season.
        by = {b["season"]: b for b in _seasons(p) if b["decision"] != "opted-out"}
        for text in (p.get("contract") or {}).get("options") or []:
            m = _OPTION_RE.match(text)
            if m:
                yr, kind = int(m.group(1)), m.group(2)
                salary = float(m.group(3)) if m.group(3) else None
                buyout = float(m.group(4) or 0.0)
            else:
                m = _OPT_OUT_RE.match(text)
                if not m:
                    continue
                yr, kind, buyout = int(m.group(1)), "opt_out", None
                salary = by[yr]["cost_m"] if yr in by else None
            if yr < season:
                continue
            b = by.get(yr)
            if kind == "opt_out":
                call = "stays" if b is not None else "walks"
            else:
                # No modeled season: control ended earlier (an earlier option
                # declined, a walk, or the projection ends), so this one is moot.
                call = b["decision"] if b is not None else "moot"
            value = b["value_m"] if b is not None else None
            margin = None
            if value is not None and salary is not None:
                margin = _r1(salary - value) if kind in ("player", "opt_out") else _r1(value - salary)
            out.append({**_row(p), "season": yr, "kind": kind if kind == "opt_out" else f"{kind}_option",
                        "call": call, "war": None if b is None else b["war"], "value_m": value,
                        "salary_m": salary, "buyout_m": buyout, "margin_m": margin})
        b = by.get(season)
        if (p["contract_status"] in ROSTER_CONTRACTS and b is not None and b["status"] == "arb"
                and _close_arb_call(b)):
            out.append({**_row(p), "season": season, "kind": "arb", "call": b["decision"], "war": b["war"],
                        "value_m": b["value_m"], "salary_m": b["cost_m"], "buyout_m": None,
                        "margin_m": _r1(b["value_m"] - b["cost_m"])})
    out.sort(key=lambda r: (r["season"], r["id"], r["kind"]))
    return out


def decisions(s: Session, snapshot_id: int) -> dict:
    players = _org_rows(s, snapshot_id)
    season, _ = _next_season_means(s, snapshot_id, [])
    season = _decision_season(s, snapshot_id, season)
    return {"next_season": season, "war_dollar_rate_m": WAR_RATE_M, "items": decision_rows(players, season)}


def free_agents(s: Session, snapshot_id: int, market_model: dict | None = None) -> dict:
    """MLB free agents with per-season mean WAR, fair contract values at the
    flat $/WAR for each length, and the market AAV estimate (``market.py``;
    ``market_model`` is the snapshot's fitted curve)."""
    rate = WAR_RATE_M
    rows = [json.loads(d) for (d,) in s.execute(select(PP.detail_json).where(
        PP.snapshot_id == snapshot_id, PP.contract_status == "free_agent",
        PP.status.in_(("mlb", "vet")))).all()]
    T = PlayerTrajectoryPoint
    first = s.execute(select(func.min(T.season)).where(
        T.snapshot_id == snapshot_id, T.kind == "projected")).scalar()
    means: dict[str, dict[int, float]] = {}
    if rows and first is not None:
        for k, season, m in s.execute(select(T.player_key, T.season, T.mean).where(
                T.snapshot_id == snapshot_id, T.kind == "projected",
                T.season < first + FA_CONTRACT_YEARS,
                T.player_key.in_([r["id"] for r in rows]))).all():
            means.setdefault(k, {})[season] = m or 0.0
    items = []
    for p in rows:
        war = [_round(means.get(p["id"], {}).get(first + k, 0.0), 2) for k in range(FA_CONTRACT_YEARS)] \
            if first is not None else []
        fair, cum = [], 0.0
        for n, w in enumerate(war, start=1):
            cum += w
            fair.append({"years": n, "war": _r1(cum), "aav_m": _r1(max(cum, 0.0) * rate / n)})
        items.append({**_row(p), "war_by_season": war, "fair_contracts": fair,
                      "last_org": p.get("last_org"), "qo_eligible": p.get("qo_eligible"),
                      "qo_history": p.get("qo_history") or [],
                      "market": p.get("market")})
    items.sort(key=lambda r: (-r["war_3yr"]["mean"], r["id"]))
    return {"first_season": first, "war_dollar_rate_m": rate, "items": items,
            "market_model": market_model}


def player_stats(s: Session, player_key: str) -> dict:
    """Career lines; empty when the DB predates ``player_stat_lines``."""
    raw = None
    if inspect(s.get_bind()).has_table(PlayerStatLines.__tablename__):
        raw = s.execute(select(PlayerStatLines.stats_json).where(
            PlayerStatLines.player_key == player_key)).scalar_one_or_none()
    body = json.loads(raw) if raw else {"batting": [], "pitching": []}
    return {"player_id": player_key, **body}


def history(s: Session, player_key: str) -> dict:
    H = PlayerProjectionHistory
    rows = s.execute(select(H).where(H.player_key == player_key)
                     .order_by(H.snapshot_id)).scalars().all()
    return {"player_id": player_key, "points": [
        {"as_of_date": h.as_of_date.isoformat(), "model_version": h.model_version,
         "roc_war": h.roc_mean, "war_3yr": h.war3_mean, "surplus_m": h.surplus_mean,
         "ranks": {"roc_war": h.rank_roc, "war_3yr": h.rank_war3, "surplus": h.rank_surplus},
         "org": h.org, "contract_status": h.contract_status} for h in rows]}


# ---------------------------------------------------------------------------
# Market signals and the waiver / DFA watch
# ---------------------------------------------------------------------------

SIGNAL_MIN_PA = 300
SIGNAL_MIN_IP = 60.0
SIGNAL_LIST = 25
AVAILABLE_DAYS = 30


def signals(s: Session, snapshot_id: int) -> dict:
    """Buy-low / sell-high: regulars on a club whose next-season mean WAR is
    furthest above / below last season's WAR."""
    T = PlayerTrajectoryPoint
    first = s.execute(select(func.min(T.season)).where(
        T.snapshot_id == snapshot_id, T.kind == "projected")).scalar()
    if first is None:
        return {"last_season": None, "next_season": None, "buy_low": [], "sell_high": []}
    last = first - 1
    past = {k: (w, pa, ip) for k, w, pa, ip in s.execute(select(T.player_key, T.war, T.pa, T.ip).where(
        T.snapshot_id == snapshot_id, T.kind == "past", T.season == last)).all()}
    nxt = dict(s.execute(select(T.player_key, T.mean).where(
        T.snapshot_id == snapshot_id, T.kind == "projected", T.season == first)).all())
    rows = []
    for (d,) in s.execute(select(PP.detail_json).where(
            PP.snapshot_id == snapshot_id, PP.org.is_not(None), PP.status.in_(("mlb", "vet")),
            PP.player_key.in_(list(past)))).all():
        p = json.loads(d)
        war, pa, ip = past[p["id"]]
        if (pa or 0) < SIGNAL_MIN_PA and (ip or 0) < SIGNAL_MIN_IP:
            continue
        nw = nxt.get(p["id"]) or 0.0
        rows.append({**_row(p), "last_war": war, "next_war": nw, "delta": _round(nw - war, 2),
                     "last_pa": pa, "last_ip": ip})
    rows.sort(key=lambda r: (-r["delta"], r["id"]))
    sell = sorted(rows, key=lambda r: (r["delta"], r["id"]))
    return {"last_season": last, "next_season": first,
            "buy_low": [r for r in rows if r["delta"] > 0][:SIGNAL_LIST],
            "sell_high": [r for r in sell if r["delta"] < 0][:SIGNAL_LIST]}


def available(s: Session, snap: "Snapshot") -> dict:
    """Players designated, released or elected free agency within the last
    ``AVAILABLE_DAYS`` days of the snapshot and not resolved since."""
    from datetime import date, timedelta

    cutoff = (date.fromisoformat(snap.as_of_date) - timedelta(days=AVAILABLE_DAYS)).isoformat()
    items = []
    for (d,) in s.execute(select(PP.detail_json).where(
            PP.snapshot_id == snap.id, PP.detail_json.contains('"availability": {'))).all():
        p = json.loads(d)
        a = p.get("availability")
        if not a or a["date"] < cutoff:
            continue
        items.append({**_row(p), "availability": a})
    items.sort(key=lambda r: (-r["war_3yr"]["mean"], r["id"]))
    return {"since": cutoff, "items": items}
