"""Load ``web/fixtures`` into the snapshot tables as a fixture snapshot.

Lets the API run (and be tested) before Phase 2 writes real snapshots. The
snapshot's ``meta_json`` carries ``is_fixture: true``, which ``/meta``
echoes. Writing is also the reference for how Phase 2 fills the tables.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import Engine, delete, inspect, select, update
from sqlalchemy.orm import Session

from diamond_projections.api.labels import fold
from diamond_projections.config import PROJECT_ROOT
from diamond_projections.models import (
    Base,
    PlayerComp,
    PlayerProjection,
    PlayerProjectionHistory,
    PlayerStatLines,
    PlayerTrajectoryPoint,
    ProjectionSnapshot,
)

DEFAULT_FIXTURES_DIR = PROJECT_ROOT / "web" / "fixtures"
SNAPSHOT_TABLES = [
    ProjectionSnapshot.__table__,
    PlayerProjection.__table__,
    PlayerTrajectoryPoint.__table__,
    PlayerComp.__table__,
    PlayerProjectionHistory.__table__,
    PlayerStatLines.__table__,
]


class RealSnapshotError(RuntimeError):
    """The current snapshot is real data; refuse to replace it without ``force``."""


def _read(fixtures_dir: Path, name: str):
    return json.loads((fixtures_dir / name).read_text(encoding="utf-8"))


def load_fixture_snapshot(
    engine: Engine,
    fixtures_dir: str | Path = DEFAULT_FIXTURES_DIR,
    *,
    create_tables: bool = False,
    force: bool = False,
) -> int:
    """Write the fixtures as a new current snapshot. Returns its id.

    ``create_tables`` creates the four snapshot tables if missing (for a
    scratch DB; a real DB gets them from Alembic). Unless ``force``, refuses
    when the current snapshot is not a fixture.
    """
    fixtures_dir = Path(fixtures_dir)
    if create_tables:
        Base.metadata.create_all(engine, tables=SNAPSHOT_TABLES, checkfirst=True)
    missing = [t.name for t in SNAPSHOT_TABLES if not inspect(engine).has_table(t.name)]
    if missing:
        raise RuntimeError(
            f"snapshot tables missing ({', '.join(missing)}): run `alembic upgrade head` "
            "or pass create_tables for a scratch DB"
        )

    players = _read(fixtures_dir, "players.json")
    trajectories = _read(fixtures_dir, "trajectories.json")
    comps = _read(fixtures_dir, "comps.json")
    meta = _read(fixtures_dir, "meta.json")
    draft_picks = _read(fixtures_dir, "draft_picks.json")
    market = _read(fixtures_dir, "market.json")
    stats = _read(fixtures_dir, "stats.json")

    with Session(engine) as s, s.begin():
        current = s.execute(
            select(ProjectionSnapshot).where(ProjectionSnapshot.is_current.is_(True))
        ).scalars().all()
        real = [c for c in current if not json.loads(c.meta_json).get("is_fixture")]
        if real and not force:
            raise RealSnapshotError(
                f"current snapshot {real[0].id} ({real[0].model_version}) is real data; "
                "pass force to replace it with fixtures"
            )
        s.execute(update(ProjectionSnapshot).values(is_current=False))

        snap = ProjectionSnapshot(
            model_version=meta["model_version"],
            as_of_date=date.fromisoformat(meta["as_of_date"]),
            generated_at=datetime.strptime(meta["generated_at"], "%Y-%m-%dT%H:%M:%SZ"),
            is_current=True,
            meta_json=json.dumps(
                {
                    "war_dollar_rate_m": meta["war_dollar_rate_m"],
                    "pool": meta["pool"],
                    "validation": meta["validation"],
                    "is_fixture": True,
                    "draft_picks": draft_picks,
                    "market": market,
                }
            ),
        )
        s.add(snap)
        s.flush()

        # One history point per fixture player: the fixture snapshot itself.
        s.execute(delete(PlayerProjectionHistory).where(
            PlayerProjectionHistory.player_key.in_([p["id"] for p in players])))
        s.execute(delete(PlayerStatLines))
        for p in players:
            key = p["id"]
            s.add(PlayerStatLines(player_key=key, stats_json=json.dumps(stats[key])))
            s.add(PlayerProjectionHistory(
                snapshot_id=snap.id, player_key=key, as_of_date=snap.as_of_date,
                model_version=meta["model_version"], roc_mean=p["roc_war"]["mean"],
                war3_mean=p["war_3yr"]["mean"], surplus_mean=p["surplus_m"]["mean"],
                rank_roc=p["ranks"]["roc_war"], rank_war3=p["ranks"]["war_3yr"],
                rank_surplus=p["ranks"]["surplus"], org=p["org"],
                contract_status=p["contract_status"]))
            s.add(
                PlayerProjection(
                    snapshot_id=snap.id,
                    player_key=key,
                    name=p["name"],
                    name_search=fold(p["name"]),
                    position=p["position"],
                    player_type=p["player_type"],
                    age=p["age"],
                    org=p["org"],
                    level=p["level"],
                    status=p["status"],
                    contract_status=p["contract_status"],
                    service_decimal=p["service_time"]["decimal"],
                    roc_p10=p["roc_war"]["p10"],
                    roc_p50=p["roc_war"]["p50"],
                    roc_p90=p["roc_war"]["p90"],
                    war3_p10=p["war_3yr"]["p10"],
                    war3_p50=p["war_3yr"]["p50"],
                    war3_p90=p["war_3yr"]["p90"],
                    surplus_p10=p["surplus_m"]["p10"],
                    surplus_p50=p["surplus_m"]["p50"],
                    surplus_p90=p["surplus_m"]["p90"],
                    roc_mean=p["roc_war"]["mean"],
                    war3_mean=p["war_3yr"]["mean"],
                    surplus_mean=p["surplus_m"]["mean"],
                    rank_roc=p["ranks"]["roc_war"],
                    rank_war3=p["ranks"]["war_3yr"],
                    rank_surplus=p["ranks"]["surplus"],
                    # The fixtures carry one rank_delta; use it for every sort key.
                    rank_delta_roc=p["rank_delta"],
                    rank_delta_war3=p["rank_delta"],
                    rank_delta_surplus=p["rank_delta"],
                    model_source=p["model_source"],
                    mlb_model_weight=p["mlb_model_weight"],
                    comps_k=comps[key]["k"],
                    detail_json=json.dumps(p, ensure_ascii=False),
                )
            )
            t = trajectories[key]
            for pt in t["past"]:
                s.add(PlayerTrajectoryPoint(snapshot_id=snap.id, player_key=key, kind="past", **pt))
            for pt in t["projected"]:
                s.add(
                    PlayerTrajectoryPoint(snapshot_id=snap.id, player_key=key, kind="projected", **pt)
                )
            for i, c in enumerate(comps[key]["comps"], start=1):
                c = dict(c)
                s.add(
                    PlayerComp(snapshot_id=snap.id, player_key=key, rank=i,
                               comp_key=c.pop("comp_id"), **c)
                )
        return snap.id
