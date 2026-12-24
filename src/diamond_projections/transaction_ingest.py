"""MLB StatsAPI transactions: offseason roster moves (2026-11-15).

The snapshot's orgs and contract statuses came from the season's last stint
and the saved RosterResource payroll pages, so signings, trades, claims,
releases and retirements after the season never showed. This ingest stores
every StatsAPI transaction (``/api/v1/transactions``, the same free endpoint
``injury_ingest`` uses) with the parent MLB club of each team resolved, and
``latest_moves`` turns them into one move per player for the snapshot.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import httpx
import pandas as pd
from sqlalchemy import text

logger = logging.getLogger(__name__)

_BASE = "https://statsapi.mlb.com/api/v1"
_HEADERS = {"User-Agent": "diamond-projections/1.0"}
# MLB, AAA, AA, High-A, Single-A, Rookie (complex + DSL). Winter leagues
# (sport 17) have no parent club and are ignored.
_SPORT_IDS = "1,11,12,13,14,16"

# Moves the snapshot applies, by StatsAPI typeCode.
MOVE_KINDS = {
    "SFA": "signed",          # signed as free agent (minor-league deal if the text says so)
    "TR": "joined",           # trade
    "CLW": "joined",          # claimed off waivers
    "SE": "joined",           # contract selected (added to the 40-man)
    "CP": "joined",           # contract purchased
    "OUT": "joined",          # outrighted to an affiliate (same org)
    "REL": "released",
    "DFA": "released",        # StatsAPI "Declared Free Agency" = elected free agency
    "RET": "retired",
}
# Moves that change an MLB club's payroll page (for contracts-stale).
PAYROLL_CODES = {"SFA", "TR", "CLW", "SE", "CP", "REL", "DFA", "RET"}


def team_orgs(client: httpx.Client, season: int) -> dict[int, str | None]:
    """team id -> parent MLB club abbreviation (MLB clubs map to themselves)."""
    from diamond_projections.snapshot import NAME_TO_ABBR

    r = client.get(f"{_BASE}/teams", params={"sportIds": _SPORT_IDS, "season": season})
    r.raise_for_status()
    teams = r.json()["teams"]
    mlb_name = {t["id"]: t["name"] for t in teams if t["sport"]["id"] == 1}
    out = {}
    for t in teams:
        parent = t["id"] if t["sport"]["id"] == 1 else t.get("parentOrgId")
        out[t["id"]] = NAME_TO_ABBR.get(mlb_name.get(parent, t.get("parentOrgName") or ""))
    return out


def fetch_transactions(client: httpx.Client, start: date, end: date) -> list[dict]:
    """All transactions in [start, end], fetched a month at a time."""
    out: list[dict] = []
    cur = start
    while cur <= end:
        stop = min(end, (cur.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1))
        r = client.get(f"{_BASE}/transactions",
                       params={"startDate": cur.isoformat(), "endDate": stop.isoformat()})
        r.raise_for_status()
        out.extend(r.json().get("transactions", []))
        cur = stop + timedelta(days=1)
    return out


def to_rows(txs: list[dict], orgs: dict[int, str | None]) -> list[dict]:
    rows = []
    for t in txs:
        person = (t.get("person") or {}).get("id")
        if not person or not t.get("id") or not t.get("date"):
            continue
        fr, to = (t.get("fromTeam") or {}).get("id"), (t.get("toTeam") or {}).get("id")
        rows.append({
            "tx_id": int(t["id"]), "date": date.fromisoformat(t["date"][:10]),
            "effective_date": (date.fromisoformat(t["effectiveDate"][:10])
                               if t.get("effectiveDate") else None),
            "mlbam_id": int(person), "type_code": t.get("typeCode") or "",
            "type_desc": t.get("typeDesc"), "from_team_id": fr, "to_team_id": to,
            "from_org": orgs.get(fr), "to_org": orgs.get(to),
            "description": t.get("description"),
        })
    return rows


def default_start(engine, today: date) -> date:
    """A week before the newest stored move (late entries get backfilled),
    or Sept 1 of the season that just ended when the table is empty."""
    with engine.connect() as c:
        last = c.execute(text("select max(date) from transactions")).scalar()
    if last:
        return date.fromisoformat(str(last)[:10]) - timedelta(days=7)
    season = today.year if today.month >= 9 else today.year - 1
    return date(season, 9, 1)


def ingest_transactions(engine, start: date | None = None, end: date | None = None) -> dict:
    from diamond_projections.models import Transaction

    end = end or date.today()
    start = start or default_start(engine, end)
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0), headers=_HEADERS,
                      follow_redirects=True) as client:
        orgs = team_orgs(client, end.year if end.month >= 3 else end.year - 1)
        rows = to_rows(fetch_transactions(client, start, end), orgs)
    rows = list({(r["tx_id"], r["mlbam_id"]): r for r in rows}.values())
    ids = sorted({r["tx_id"] for r in rows})
    with engine.begin() as conn:
        for i in range(0, len(ids), 500):
            conn.execute(Transaction.__table__.delete().where(
                Transaction.__table__.c.tx_id.in_(ids[i:i + 500])))
        if rows:
            conn.execute(Transaction.__table__.insert(), rows)
    logger.info("transactions %s..%s: %d rows", start, end, len(rows))
    return {"start": start, "end": end, "rows": len(rows),
            "affiliated": sum(1 for r in rows if r["to_org"] or r["from_org"])}


def latest_moves(tx: pd.DataFrame) -> dict[int, dict]:
    """Each player's latest applied move, as {kind, org, minor, date, description}.

    ``kind`` is signed / joined / released / retired (``MOVE_KINDS``).
    ``org`` is the club he belongs to after the move (None when released or
    retired). Moves involving no MLB organization (winter leagues) are
    skipped. Same-day ties go to the higher transaction id.
    """
    if tx is None or tx.empty:
        return {}
    d = tx[tx["type_code"].isin(MOVE_KINDS)].copy()
    d = d[d["to_org"].notna() | d["from_org"].notna()]
    d = d.sort_values(["date", "tx_id"])
    out: dict[int, dict] = {}
    for r in d.itertuples(index=False):
        kind = MOVE_KINDS[r.type_code]
        desc = r.description or ""
        out[int(r.mlbam_id)] = {
            "kind": kind,
            "org": None if kind in ("released", "retired") else (r.to_org or r.from_org),
            "minor": kind == "signed" and "minor league contract" in desc.lower(),
            "date": str(r.date)[:10], "description": desc,
        }
    return out


# Waiver / DFA watch. A player is "available" when his latest roster move is
# one of these and nothing has resolved it since (claim, outright, signing,
# trade, selection). StatsAPI's "DFA" code is a free-agency *election*;
# designations for assignment are "DES".
AVAILABLE_KINDS = {"DES": "designated", "REL": "released", "DFA": "elected_fa"}
RESOLVING_CODES = {"CLW", "OUT", "SFA", "TR", "SE", "CP", "RET"}


def availability(tx: pd.DataFrame) -> dict[int, dict]:
    """{mlbam: {kind, date, description, from_org}} for players whose latest
    availability-relevant move left them designated, released or a free agent."""
    if tx is None or tx.empty:
        return {}
    d = tx[tx["type_code"].isin(set(AVAILABLE_KINDS) | RESOLVING_CODES)]
    d = d[d["to_org"].notna() | d["from_org"].notna()].sort_values(["date", "tx_id"])
    out: dict[int, dict] = {}
    for r in d.itertuples(index=False):
        mid = int(r.mlbam_id)
        if r.type_code in AVAILABLE_KINDS:
            out[mid] = {"kind": AVAILABLE_KINDS[r.type_code], "date": str(r.date)[:10],
                        "description": r.description or "",
                        "from_org": r.from_org if isinstance(r.from_org, str) else
                        (r.to_org if isinstance(r.to_org, str) else None)}
        else:
            out.pop(mid, None)
    return out


def stale_contract_orgs(tx: pd.DataFrame, contracts: pd.DataFrame) -> dict[str, list[str]]:
    """Clubs whose payroll page has changed since it was saved: MLB-contract
    signings, trades, claims, 40-man adds, releases and retirements dated
    after that club's contracts ``as_of``. -> {org: [descriptions]}."""
    from diamond_projections.snapshot import SLUG_TO_ABBR

    if tx is None or tx.empty or contracts is None or contracts.empty:
        return {}
    saved = (contracts.assign(org=contracts["team"].map(SLUG_TO_ABBR))
             .groupby("org")["as_of"].max().map(lambda v: str(v)[:10]).to_dict())
    d = tx[tx["type_code"].isin(PAYROLL_CODES)]
    d = d[~((d["type_code"] == "SFA")
            & d["description"].fillna("").str.lower().str.contains("minor league contract"))]
    # Releases, free-agency elections and retirements are mostly minor
    # leaguers, who aren't on a payroll page: count only players who are.
    on_page = set(contracts["mlb_id"].astype(int))
    d = d[~d["type_code"].isin({"REL", "DFA", "RET"}) | d["mlbam_id"].isin(on_page)]
    out: dict[str, list[str]] = {}
    for r in d.itertuples(index=False):
        for org in {r.to_org, r.from_org} - {None}:
            if org in saved and str(r.date)[:10] > saved[org]:
                out.setdefault(org, []).append(f"{str(r.date)[:10]} {r.description}")
    return dict(sorted(out.items()))


# MLB club team ids (StatsAPI sport 1); stable since 2005.
MLB_TEAM_IDS = frozenset({108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
                          121, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144,
                          145, 146, 147, 158})
_SEASON_START, _SEASON_END = (3, 20), (10, 1)


def mlb_il_days(tx: pd.DataFrame) -> pd.DataFrame:
    """Actual MLB injured-list days per (mlbam_id, year), from transactions.

    A stint starts at a placement on an MLB club's injured / disabled list
    and ends at the player's next transaction with an MLB club that is not
    another IL placement or transfer (activation, option, trade, release,
    ...), or at season's end. Only regular-season days count (Mar 20-Oct 1).
    Replaces ``player_injuries.days_missed``, which is the IL type's nominal
    length (10/15/60, and 162 for the minors' full-season list from 2023) and
    so drifts between eras.
    """
    d = tx[tx["to_team_id"].isin(MLB_TEAM_IDS) | tx["from_team_id"].isin(MLB_TEAM_IDS)].copy()
    desc = d["description"].fillna("").str.lower()
    on_list = desc.str.contains("injured list") | desc.str.contains("disabled list")
    d["placed"] = on_list & desc.str.contains(" placed ")
    d["transfer"] = on_list & desc.str.contains("transferred")
    d["day"] = pd.to_datetime(d["effective_date"].fillna(d["date"]))
    d = d.sort_values(["mlbam_id", "day", "tx_id"])
    out: dict[tuple[int, int], float] = {}
    for mid, g in d.groupby("mlbam_id", sort=False):
        start = None
        for r in g.itertuples(index=False):
            if r.placed:
                if start is None:
                    start = r.day
                continue
            if r.transfer:
                continue
            if start is not None:
                _add_stint(out, int(mid), start, r.day)
                start = None
        if start is not None:
            _add_stint(out, int(mid), start, None)
    return pd.DataFrame([(m, y, v) for (m, y), v in out.items()],
                        columns=["mlbam_id", "year", "il_days"])


def _add_stint(out: dict, mid: int, start, end) -> None:
    y = start.year
    lo = max(start, pd.Timestamp(y, *_SEASON_START))
    hi_cap = pd.Timestamp(y, *_SEASON_END)
    hi = hi_cap if end is None or end.year != y else min(end, hi_cap)
    days = (hi - lo).days
    if days > 0:
        out[(mid, y)] = out.get((mid, y), 0.0) + days


# ---------------------------------------------------------------------------
# Minor-league options and the 40-man roster (2026-12-07)
# ---------------------------------------------------------------------------

OPTION_YEARS = 3
# An option year is used in a season with 20+ days on optional assignment.
OPTION_DAYS_USED = 20
# Players with 5+ years of MLB service can refuse an optional assignment.
OPTION_CONSENT_SERVICE = 5.0
# Moves that end an optional assignment (back to MLB, or off the 40-man).
_OPTION_END = {"CU", "SE", "CP", "PUR", "DES", "REL", "CLW", "OUT", "RET", "DFA", "SFA"}


def option_years(tx: pd.DataFrame) -> dict[int, list[int]]:
    """Seasons each player used a minor-league option, from transactions.

    An optional assignment starts at an "optioned" move (StatsAPI ``OPT``)
    and ends at the player's next recall, selection, designation, release,
    claim, outright, retirement or free-agency move, or at season's end
    (Mar 20-Oct 1 counted, as for IL days). A season with ``OPTION_DAYS_USED``
    or more such days uses one of his ``OPTION_YEARS``. Not modeled: the
    fourth option some players get, and options used before the feed starts
    (2010). A trade while optioned doesn't end the assignment.
    """
    if tx.empty:
        return {}
    d = tx[tx["type_code"].isin(_OPTION_END | {"OPT"})].copy()
    d["day"] = pd.to_datetime(d["effective_date"].fillna(d["date"]))
    d = d.sort_values(["mlbam_id", "day", "tx_id"])
    out: dict[int, list[int]] = {}
    for mid, g in d.groupby("mlbam_id", sort=False):
        if not (g["type_code"] == "OPT").any():
            continue
        days: dict[tuple[int, int], float] = {}
        start = None
        for r in g.itertuples(index=False):
            if r.type_code == "OPT":
                if start is None:
                    start = r.day
            elif start is not None:
                _add_option_days(days, int(mid), start, r.day)
                start = None
        if start is not None:
            _add_option_days(days, int(mid), start, None)
        used = sorted(y for (_, y), v in days.items() if v >= OPTION_DAYS_USED)
        if used:
            out[int(mid)] = used
    return out


def _add_option_days(out: dict, mid: int, start, end) -> None:
    """Like ``_add_stint``, but an assignment can run across seasons (an
    option in September that is never recalled carries into next year)."""
    last = (end.year if end is not None else start.year)
    for y in range(start.year, last + 1):
        lo = max(start, pd.Timestamp(y, *_SEASON_START))
        hi = pd.Timestamp(y, *_SEASON_END)
        if end is not None:
            hi = min(hi, end)
        if hi > lo:
            out[(mid, y)] = out.get((mid, y), 0.0) + (hi - lo).days


def options_summary(used: list[int], on_40man: bool, service_years: float | None) -> dict:
    """Detail-panel block: who can be sent down without waivers."""
    left = max(0, OPTION_YEARS - len(used))
    return {
        "on_40man": on_40man,
        "used": used,
        "left": left,
        # False: 5+ years of service, so he must consent to an option.
        "optionable": (service_years or 0.0) < OPTION_CONSENT_SERVICE,
    }


def fetch_40man(client: httpx.Client) -> list[dict]:
    """Current 40-man roster of every MLB club (``/teams/{id}/roster``)."""
    from diamond_projections.snapshot import NAME_TO_ABBR

    r = client.get(f"{_BASE}/teams", params={"sportId": 1})
    r.raise_for_status()
    rows = []
    for t in r.json()["teams"]:
        org = NAME_TO_ABBR.get(t["name"])
        if org is None:
            continue
        rr = client.get(f"{_BASE}/teams/{t['id']}/roster", params={"rosterType": "40Man"})
        rr.raise_for_status()
        for e in rr.json().get("roster", []):
            pid = (e.get("person") or {}).get("id")
            if pid:
                rows.append({"mlbam_id": pid, "org": org,
                             "status_code": (e.get("status") or {}).get("code"),
                             "position": (e.get("position") or {}).get("abbreviation")})
    return rows


def ingest_40man(engine, client: httpx.Client | None = None, today: date | None = None) -> int:
    """Replace ``roster_40man`` with today's 40-man rosters; → rows written."""
    from diamond_projections.models import Roster40Man

    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0), headers=_HEADERS,
                                    follow_redirects=True)
    try:
        rows = fetch_40man(client)
    finally:
        if own:
            client.close()
    if len({r["org"] for r in rows}) < 30:
        raise RuntimeError(f"40-man rosters for only {len({r['org'] for r in rows})} clubs")
    as_of = today or date.today()
    rows = list({r["mlbam_id"]: {**r, "as_of": as_of} for r in rows}.values())
    with engine.begin() as conn:
        conn.execute(Roster40Man.__table__.delete())
        conn.execute(Roster40Man.__table__.insert(), rows)
    logger.info("40-man rosters: %d players", len(rows))
    return len(rows)


def parse_standings(payload: dict, season: int) -> list[dict]:
    """StatsAPI ``/standings`` -> one {org, season, wins, losses} per club."""
    from diamond_projections.snapshot import NAME_TO_ABBR

    out = []
    for div in payload.get("records", []):
        for t in div.get("teamRecords", []):
            org = NAME_TO_ABBR.get((t.get("team") or {}).get("name"))
            if org is not None:
                out.append({"org": org, "season": int(season), "wins": int(t.get("wins") or 0),
                            "losses": int(t.get("losses") or 0)})
    return out


def ingest_standings(engine, season: int, client: httpx.Client | None = None,
                     today: date | None = None) -> int:
    """Replace ``mlb_standings`` with ``season``'s current records."""
    from diamond_projections.models import MLBStandings

    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0), headers=_HEADERS,
                                    follow_redirects=True)
    try:
        r = client.get(f"{_BASE}/standings", params={
            "leagueId": "103,104", "season": season, "standingsTypes": "regularSeason"})
        r.raise_for_status()
        rows = parse_standings(r.json(), season)
    finally:
        if own:
            client.close()
    if len({x["org"] for x in rows}) < 30:
        raise RuntimeError(f"standings for only {len({x['org'] for x in rows})} clubs")
    as_of = today or date.today()
    MLBStandings.__table__.create(engine, checkfirst=True)   # runs without a manual migration
    with engine.begin() as conn:
        conn.execute(MLBStandings.__table__.delete())
        conn.execute(MLBStandings.__table__.insert(), [{**x, "as_of": as_of} for x in rows])
    return len(rows)
