"""FastAPI app serving ``web/API_CONTRACT.md`` (v1) from the current snapshot.

Env:
  DIAMOND_API_DB            SQLite file to read (default ``data/diamond.db``).
  DIAMOND_API_CORS_ORIGINS  Extra allowed origins, comma-separated
                            (``http://localhost:3000`` is always allowed).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

from diamond_projections.api import store
from diamond_projections.api.labels import (
    CONTRACTS,
    ORDERS,
    PLAYER_TYPES,
    POSITIONS,
    SORTS,
    STATUSES,
)
from diamond_projections.config import DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
# no-cache = store, but revalidate every time (a cheap 304 when the ETag
# matches). max-age let browsers serve a superseded snapshot for 5 minutes.
CACHE_CONTROL = "public, no-cache"


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, param: str | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.param = status, code, message, param


def _invalid(param: str, message: str) -> ApiError:
    return ApiError(422, "invalid_param", message, param)


def _error_response(status: int, code: str, message: str, param: str | None = None):
    err = {"code": code, "message": message}
    if param is not None:
        err["param"] = param
    return JSONResponse({"error": err}, status_code=status)


# ---------------------------------------------------------------------------
# Query-string parsing. Done by hand (not FastAPI's validators) so every
# failure maps to the contract's 422 body with the right ``param``.
# ---------------------------------------------------------------------------


def _raw(request: Request, name: str) -> str | None:
    values = request.query_params.getlist(name)
    if not values:
        return None
    return ",".join(values) if len(values) > 1 else values[0]


def _list(request: Request, name: str, allowed: list[str] | None = None) -> list[str]:
    raw = _raw(request, name)
    if not raw:
        return []
    items = [s.strip() for s in raw.split(",") if s.strip()]
    if allowed is not None:
        bad = [i for i in items if i not in allowed]
        if bad:
            raise _invalid(name, f"invalid {name} value(s): {', '.join(bad)}")
    return items


def _enum(request: Request, name: str, allowed: list[str], default: str | None) -> str | None:
    raw = (_raw(request, name) or "").strip()
    if not raw:
        return default
    if raw not in allowed:
        raise _invalid(name, f"{name} must be one of {', '.join(allowed)}")
    return raw


def _number(request: Request, name: str) -> float | None:
    raw = (_raw(request, name) or "").strip()
    if not raw:
        return None
    try:
        v = float(raw)
    except ValueError:
        raise _invalid(name, f"{name} must be a number") from None
    if not math.isfinite(v):
        raise _invalid(name, f"{name} must be a finite number")
    return v


def _int(request: Request, name: str, default: int, lo: int, hi: int | None) -> int:
    v = _number(request, name)
    if v is None:
        return default
    rng = f"{lo}..{hi}" if hi is not None else f">= {lo}"
    if not v.is_integer() or v < lo or (hi is not None and v > hi):
        raise _invalid(name, f"{name} must be an integer {rng}")
    return int(v)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


# Bump when a response's shape or derived fields change, so clients holding
# an old body don't get a 304 for it (2: headshot/logo URLs, data dates;
# 3: Band.mean, rankings sorted by mean; 4: /teams, player history;
# 5: payroll, non-tenders, Rule 5, /free-agents, detail by_season + dist;
# 6: /signals, /available, FA last_org + qo_eligible; 7: /decisions;
# 8: /draft-picks; 9: options, team forty_man; 10: free-agent market AAV;
# 11: qo_history, contract incentives; 12: season progress; 13: player stats).
RESPONSE_REVISION = 13


def _etag(snap: store.Snapshot) -> str:
    # Snapshot id + build time: two snapshots built the same day (same model
    # version and as-of date) must not share a tag, or browsers keep the old one.
    key = f"{RESPONSE_REVISION}|{snap.id}|{snap.generated_at}|{snap.model_version}|{snap.as_of_date}".encode()
    return '"' + hashlib.sha256(key).hexdigest()[:20] + '"'


def _cached(request: Request, snap: store.Snapshot, body) -> Response:
    """JSON response with snapshot-keyed caching; 304 on a matching If-None-Match.
    ``body`` may be a callable, built only when the client's copy is stale."""
    etag = _etag(snap)
    headers = {"Cache-Control": CACHE_CONTROL, "ETag": etag}
    inm = request.headers.get("if-none-match")
    if inm and (inm.strip() == "*" or etag in [t.strip().removeprefix("W/") for t in inm.split(",")]):
        return Response(status_code=304, headers=headers)
    if callable(body):
        body = body()
    content = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
    return Response(content=content, media_type="application/json", headers=headers)


def _cors_origins(extra: list[str] | None) -> list[str]:
    env = [o.strip() for o in os.getenv("DIAMOND_API_CORS_ORIGINS", "").split(",") if o.strip()]
    return list(dict.fromkeys(DEFAULT_ORIGINS + env + (extra or [])))


def create_app(db_path: str | Path | None = None, cors_origins: list[str] | None = None) -> FastAPI:
    db_path = db_path or os.getenv("DIAMOND_API_DB") or DATA_DIR / "diamond.db"
    engine = store.readonly_engine(db_path)

    app = FastAPI(title="Diamond Projections API", version="v1", docs_url="/v1/docs",
                  openapi_url="/v1/openapi.json", redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(cors_origins),
        allow_methods=["GET"],
        allow_headers=["*"],
        expose_headers=["ETag"],
    )

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return _error_response(e.status, e.code, e.message, e.param)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, e: StarletteHTTPException):
        if e.status_code == 404:
            return _error_response(404, "not_found", "not found")
        if e.status_code == 405:
            return _error_response(405, "invalid_param", "method not allowed")
        return _error_response(e.status_code, "internal", str(e.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, e: RequestValidationError):
        loc = e.errors()[0].get("loc", []) if e.errors() else []
        return _error_response(422, "invalid_param", "invalid parameter", str(loc[-1]) if loc else None)

    @app.exception_handler(store.NoSnapshotError)
    async def _no_snapshot(_: Request, e: store.NoSnapshotError):
        return _error_response(500, "internal", str(e))

    @app.exception_handler(Exception)
    async def _internal(_: Request, e: Exception):
        logger.exception("unhandled API error")
        return _error_response(500, "internal", "internal server error")

    v1 = APIRouter(prefix="/v1")

    def _require_player(s: Session, snap: store.Snapshot, player_id: str):
        if not store.player_exists(s, snap.id, player_id):
            raise ApiError(404, "not_found", f"player {player_id} not found")

    @v1.get("/rankings")
    def rankings(request: Request):
        f = store.RankingsFilter(
            position=_list(request, "position", POSITIONS),
            player_type=_enum(request, "player_type", PLAYER_TYPES, None),
            age_min=_number(request, "age_min"),
            age_max=_number(request, "age_max"),
            org=[o.upper() for o in _list(request, "org")],
            status=_list(request, "status", STATUSES),
            service_min=_number(request, "service_min"),
            service_max=_number(request, "service_max"),
            contract=_list(request, "contract", CONTRACTS),
            q=_raw(request, "q"),
        )
        sort = _enum(request, "sort", SORTS, "roc_war")
        order = _enum(request, "order", ORDERS, "desc")
        limit = _int(request, "limit", 200, 1, 1000)
        offset = _int(request, "offset", 0, 0, 10**9)  # SQLite overflows past int64
        if f.age_min is not None and f.age_max is not None and f.age_min > f.age_max:
            raise _invalid("age_min", "age_min must be <= age_max")
        if f.service_min is not None and f.service_max is not None and f.service_min > f.service_max:
            raise _invalid("service_min", "service_min must be <= service_max")
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            items, total = store.rankings(s, snap.id, f, sort, order, limit, offset)
        body = {"items": items, "total": total, "limit": limit, "offset": offset,
                "sort": sort, "order": order}
        return _cached(request, snap, body)

    @v1.get("/players/{player_id}")
    def player(request: Request, player_id: str):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            detail = store.player_detail(s, snap.id, player_id)
        if detail is None:
            raise ApiError(404, "not_found", f"player {player_id} not found")
        return _cached(request, snap, detail)

    @v1.get("/players/{player_id}/trajectory")
    def trajectory(request: Request, player_id: str):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            _require_player(s, snap, player_id)
            body = store.trajectory(s, snap.id, player_id)
        return _cached(request, snap, body)

    @v1.get("/players/{player_id}/comps")
    def comps(request: Request, player_id: str):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            _require_player(s, snap, player_id)
            limit = _int(request, "limit", 10, 1, 30)
            body = store.comps(s, snap.id, player_id, limit)
        return _cached(request, snap, body)

    @v1.get("/players/{player_id}/history")
    def history(request: Request, player_id: str):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            _require_player(s, snap, player_id)
            body = store.history(s, player_id)
        return _cached(request, snap, body)

    @v1.get("/players/{player_id}/stats")
    def player_stats(request: Request, player_id: str):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            _require_player(s, snap, player_id)
            body = store.player_stats(s, player_id)
        return _cached(request, snap, body)

    @v1.get("/teams")
    def teams(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            # League-wide: parses every detail_json, so skip it on a 304.
            return _cached(request, snap, lambda: store.teams(s, snap.id))

    @v1.get("/teams/{org}")
    def team(request: Request, org: str):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            body = store.team(s, snap.id, org.upper())
        if body is None:
            raise ApiError(404, "not_found", f"team {org} not found")
        return _cached(request, snap, body)

    @v1.get("/signals")
    def signals(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            # League-wide: parses every detail_json, so skip it on a 304.
            return _cached(request, snap, lambda: store.signals(s, snap.id))

    @v1.get("/decisions")
    def decisions(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            # League-wide: parses every detail_json, so skip it on a 304.
            return _cached(request, snap, lambda: store.decisions(s, snap.id))

    @v1.get("/draft-picks")
    def draft_picks(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
        return _cached(request, snap, store.draft_picks(snap))

    @v1.get("/available")
    def available(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            body = store.available(s, snap)
        return _cached(request, snap, body)

    @v1.get("/free-agents")
    def free_agents(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            # League-wide: parses every detail_json, so skip it on a 304.
            return _cached(request, snap, lambda: store.free_agents(s, snap.id, snap.meta.get("market")))

    @v1.get("/filters")
    def filters(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            body = store.filters(s, snap.id)
        return _cached(request, snap, body)

    @v1.get("/meta")
    def meta(request: Request):
        with Session(engine) as s:
            snap = store.current_snapshot(s)
            body = store.meta(s, snap)
        return _cached(request, snap, body)

    app.include_router(v1)
    return app
