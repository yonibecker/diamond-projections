"""Read-only queries over the projection snapshot tables.

Everything here reads only ``projection_snapshots``, ``player_projections``,
``player_trajectory_points`` and ``player_comps`` for the snapshot whose
``is_current`` is true, so the server is unchanged when Phase 2 starts
writing real snapshots.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Engine, and_, asc, create_engine, desc, func, or_, select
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
    }
