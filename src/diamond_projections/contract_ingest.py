"""MLB contract ingest from FanGraphs RosterResource payroll pages.

Source choice (researched 2026-11-12). See CLAUDE.md "Phase 3:
contracts + surplus value" for the full write-up.

  - **FanGraphs RosterResource** (``/roster-resource/payroll/<team>``)
    is the chosen source. Each team page embeds a ``__NEXT_DATA__``
    JSON blob with one record per player under control: the MLBAM id
    (which maps straight to ``players.mlb_id``), service time, contract
    type, and a per-season row with salary, status (GUARANTEED / ARB n /
    PRE-ARB / CLUB OPTION / OPT OUT / FREE AGENT ...), option buyout,
    and FanGraphs' own arb-salary projection. robots.txt allows the
    path, and the project already scrapes FG's prospect board the same
    way (``amateur_ingest``). Caveat: the FG ToS asks users to access
    the site "through the interface", so this is fine for internal or
    personal use. A commercial public deploy should license the data.
  - Spotrac: robots.txt explicitly disallows ClaudeBot and anthropic-ai
    on all content pages. Not used.
  - Cot's Baseball Contracts (Baseball Prospectus): behind an Anubis
    proof-of-work bot challenge, and the data is free text with no
    MLBAM ids. Not used.
  - Baseball Reference: the Sports Reference data-use policy forbids
    building tools or sites on scraped data without permission.
    Not used.
  - MLB Stats API: has no salary or contract endpoints.

FanGraphs sits behind Cloudflare. A burst of requests (or an IP with
poor reputation) gets an interactive "Just a moment..." challenge
instead of the page. We do **not** try to solve or bypass it. The
fetcher recognizes the challenge page, raises ``FetchBlocked``, and
the ingest reports which teams were blocked. To ingest anyway, save
the pages from a normal browser session and run
``diamond ingest-contracts --from-dir <dir>``. Files are named
``<team-slug>.html``, e.g. ``yankees.html``.

Modeled salaries. A pre-arb season with no figure gets the league
minimum (``salary_source='modeled_league_min'``). An arb season with
no figure keeps ``salary=NULL``. ``value.surplus_value`` models it as
a share of projected value (``value.ARB_SHARE_OF_VALUE``), because a
documented, performance-based estimate needs the WAR projection,
which isn't available at ingest time. Players not on any payroll page
(most prospects) have no rows, and the valuation builds a default
pre-arb → arb → FA schedule for them.
"""

from __future__ import annotations

import html as _html
import json
import logging
import re
import subprocess
import time
from collections import Counter
from datetime import date
from pathlib import Path

from diamond_projections.db import Session
from diamond_projections.models import Contract, Player
from diamond_projections import value as V

logger = logging.getLogger(__name__)

_BASE = "https://www.fangraphs.com/roster-resource/payroll"
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_DEFAULT_RATE_LIMIT_S = 5.0
_RETRY_ATTEMPTS = 3
_NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', flags=re.DOTALL,
)
_CHALLENGE_MARKERS = ("_cf_chl_opt", "challenge-platform", "Just a moment...")
# Chrome's "save" of a view-source: tab wraps each source line in an
# escaped <td class="line-content">; real "<" in the source is always &lt;.
_VIEW_SOURCE_CELL_RE = re.compile(r'<td class="line-content">(.*?)</td>', flags=re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
SOURCE = "fangraphs_rosterresource"

# FanGraphs RosterResource URL slugs for the 30 clubs.
TEAM_SLUGS = (
    "angels", "astros", "athletics", "blue-jays", "braves", "brewers",
    "cardinals", "cubs", "diamondbacks", "dodgers", "giants", "guardians",
    "mariners", "marlins", "mets", "nationals", "orioles", "padres",
    "phillies", "pirates", "rangers", "rays", "red-sox", "reds",
    "rockies", "royals", "tigers", "twins", "white-sox", "yankees",
)

_REQUIRED_SUMMARY_KEYS = ("MLBAMID", "ContractId", "ContractType")
_REQUIRED_YEAR_KEYS = ("Season", "Type", "Salary")

# FG per-season "Type" → (normalized status, option_type, is_guaranteed).
# "POST OPT OUT" is the final guaranteed season after the last opt-out
# point. The player can still walk before it, so it belongs to the
# opt-out run.
_TYPE_MAP: dict[str, tuple[str, str | None, bool]] = {
    "GUARANTEED": (V.STATUS_GUARANTEED, None, True),
    "CLUB OPTION": (V.STATUS_CLUB_OPTION, "club", False),
    "PLAYER OPTION": (V.STATUS_PLAYER_OPTION, "player", False),
    "MUTUAL OPTION": (V.STATUS_MUTUAL_OPTION, "mutual", False),
    "VESTING OPTION": (V.STATUS_VESTING_OPTION, "vesting", False),
    "OPT OUT": (V.STATUS_OPT_OUT, None, True),
    "POST OPT OUT": (V.STATUS_OPT_OUT, None, True),
    "PRE-ARB": (V.STATUS_PRE_ARB, None, False),
    "PRE-ARB (TBD)": (V.STATUS_PRE_ARB, None, False),
    "ARB (TBD)": (V.STATUS_ARB, None, False),
    "ARB 1": (V.STATUS_ARB, None, False),
    "ARB 2": (V.STATUS_ARB, None, False),
    "ARB 3": (V.STATUS_ARB, None, False),
    "ARB 4": (V.STATUS_ARB, None, False),
    "FREE AGENT": (V.STATUS_FREE_AGENT, None, False),
    # Variants seen on the 2027 pages. FG cuts the label at 24 chars, so
    # "(NON-GUARANT" / "(NOT DISPLAYE" are the literal stored strings.
    "VESTING": (V.STATUS_VESTING_OPTION, "vesting", False),
    "VESTING/CLUB": (V.STATUS_VESTING_OPTION, "vesting", False),
    "CLUB OPTION (NON-GUARANT": (V.STATUS_CLUB_OPTION, "club", False),
    "PRE-ARB (PLACEHOLDER)": (V.STATUS_PRE_ARB, None, False),
    "FREE AGENT (DISPLAYED)": (V.STATUS_FREE_AGENT, None, False),
    "FREE AGENT (NOT DISPLAYE": (V.STATUS_FREE_AGENT, None, False),
    # Off the 40-man roster but still owed the contract (e.g. outrighted
    # or restricted list); raw_type keeps the label for anyone filtering.
    "NOT 40 MAN": (V.STATUS_GUARANTEED, None, True),
}
_ARB_N_RE = re.compile(r"^ARB (\d)$")


class FetchBlocked(RuntimeError):
    """FanGraphs served a bot challenge instead of the page."""


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def _is_challenge(body: str) -> bool:
    head = body[:20_000]
    return "__NEXT_DATA__" not in head and any(m in head for m in _CHALLENGE_MARKERS)


def fetch_team_page(slug: str, timeout_s: float = 30.0) -> str:
    """Fetch one team's payroll page HTML, with exponential backoff.

    A Cloudflare challenge raises ``FetchBlocked`` after one backoff
    retry. We never try to solve the challenge.
    """
    url = f"{_BASE}/{slug}"
    last_err: Exception | None = None
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            result = subprocess.run(
                ["curl", "-sSL", "--max-time", str(int(timeout_s)),
                 "--retry", "0", "-H", f"User-Agent: {_USER_AGENT}",
                 "-w", "%{http_code}", url],
                capture_output=True, text=True, check=True,
            )
            body, code_str = result.stdout[:-3], result.stdout[-3:]
            if _is_challenge(body):
                raise FetchBlocked(f"Cloudflare challenge on {url} (HTTP {code_str})")
            code = int(code_str)
            if code >= 400:
                raise RuntimeError(f"HTTP {code} fetching {url}")
            return body
        except FetchBlocked as e:
            last_err = e
            if attempt >= 1:
                raise
        except (subprocess.CalledProcessError, RuntimeError, ValueError) as e:
            last_err = e
        wait = 2 ** (attempt + 1)
        logger.warning("FG payroll %s attempt %d failed (%s); retrying in %ds",
                       slug, attempt + 1, last_err, wait)
        time.sleep(wait)
    assert last_err is not None
    raise last_err


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def extract_payroll(html: str) -> tuple[int | None, list[dict]]:
    """Return ``(page_season, contract_records)`` from a payroll page.

    Raises RuntimeError when the page has no ``__NEXT_DATA__`` or no
    ``dataContract`` array (a schema change or a challenge page), or
    when a record is missing a required field.
    """
    m = _NEXT_DATA_RE.search(html)
    if not m and 'class="line-content"' in html:
        html = "\n".join(_html.unescape(_TAG_RE.sub("", c))
                         for c in _VIEW_SOURCE_CELL_RE.findall(html))
        m = _NEXT_DATA_RE.search(html)
    if not m:
        if _is_challenge(html):
            raise FetchBlocked("page is a Cloudflare challenge, not a payroll page")
        raise RuntimeError("No __NEXT_DATA__ in payroll page")
    data = json.loads(m.group(1))
    queries = (data.get("props", {}).get("pageProps", {})
               .get("dehydratedState", {}).get("queries", []))
    for q in queries:
        d = q.get("state", {}).get("data")
        if isinstance(d, dict) and isinstance(d.get("dataContract"), list):
            key = q.get("queryKey") or []
            season = None
            if len(key) > 1 and isinstance(key[1], dict):
                season = key[1].get("season")
            records = d["dataContract"]
            for r in records:
                summ = r.get("contractSummary") or {}
                missing = [k for k in _REQUIRED_SUMMARY_KEYS if k not in summ]
                if missing or not isinstance(r.get("contractYears"), list):
                    raise RuntimeError(
                        f"FG payroll schema changed: contractSummary missing {missing}")
                for y in r["contractYears"]:
                    ym = [k for k in _REQUIRED_YEAR_KEYS if k not in y]
                    if ym:
                        raise RuntimeError(
                            f"FG payroll schema changed: contractYears missing {ym}")
            return (int(season) if season is not None else None), records
    raise RuntimeError("No dataContract array in __NEXT_DATA__; FG schema may have changed")


def _arb_year_for(raw_type: str, fg_arb_year, service_years: float | None,
                  season: int, base_season: int | None) -> int | None:
    m = _ARB_N_RE.match(raw_type)
    if m:
        return int(m.group(1))
    if fg_arb_year:
        return int(fg_arb_year)
    if service_years is None or base_season is None:
        return None
    # Service time on the page is as of the end of the prior season.
    # Each later season adds a year. Arb 1 = entering with 3.xxx years.
    entering = service_years + max(0, season - base_season)
    return max(1, min(4, int(entering) - 2))


def deferral_note(summ: dict) -> str | None:
    """FG's long payroll note when the contract defers money, else None.

    FG flags deferrals in ``ContractSummaryPayrollNote`` ("Deferrals lower
    AAV") and spells them out in ``LongContractSummaryPayrollNote`` ("$68
    million deferred annually, to be paid 10 years after the contract
    year"). Either note mentioning a deferral counts.
    """
    short = summ.get("ContractSummaryPayrollNote") or ""
    long = summ.get("LongContractSummaryPayrollNote") or ""
    if "defer" not in (short + " " + long).lower():
        return None
    return (long or short).strip() or None


_INCENTIVE_TEXT_KEYS = ("description", "Description", "note", "Note", "Notes",
                        "incentive", "Incentive", "text", "Text")


def incentive_note(record: dict) -> str | None:
    """FG's incentive terms for a contract, as one line, else None.

    FG lists them in the record's ``incentivesAll`` (falling back to
    ``incentives``). Every page saved on 2026-11-12 had both empty, so the
    item shape is unconfirmed: strings are used as they are, dicts by their
    first text-like field, and anything else as its JSON.
    """
    items = record.get("incentivesAll") or record.get("incentives") or []
    if isinstance(items, (str, dict)):
        items = [items]
    parts: list[str] = []
    for it in items:
        if isinstance(it, str):
            text = it
        elif isinstance(it, dict):
            text = next((str(it[k]) for k in _INCENTIVE_TEXT_KEYS
                         if isinstance(it.get(k), str) and it[k].strip()), None)
            if text is None:
                text = json.dumps(it, sort_keys=True)
        else:
            text = json.dumps(it)
        text = text.strip()
        if text and text not in parts:
            parts.append(text)
    return "; ".join(parts) or None


def parse_contract_records(records: list[dict], team: str,
                           page_season: int | None) -> tuple[list[dict], Counter]:
    """Flatten FG records into ``contracts`` row dicts.

    Returns ``(rows, skipped)``. ``skipped`` counts seasons dropped
    because of an unrecognized FG Type, which is logged so a new FG
    vocabulary shows up loudly instead of being silently mis-mapped.
    """
    rows: list[dict] = []
    skipped: Counter = Counter()
    for r in records:
        summ = r["contractSummary"]
        mlb_id = summ.get("MLBAMID")
        if not mlb_id:
            skipped["no_mlbam_id"] += 1
            continue
        svc_raw = summ.get("servicetime") or summ.get("servicetimeFallback")
        svc = V.parse_service_time(svc_raw)
        deferral = deferral_note(summ)
        incentives = incentive_note(r)
        for y in r["contractYears"]:
            raw_type = (y.get("Type") or "").strip()
            mapped = _TYPE_MAP.get(raw_type.upper())
            if mapped is None:
                skipped[f"type:{raw_type}"] += 1
                logger.warning("Unknown FG contract Type %r (%s %s)",
                               raw_type, summ.get("playerName"), y.get("Season"))
                continue
            status, option_type, guaranteed = mapped
            season = int(y["Season"])
            salary = y.get("Salary")
            salary_source = "contract" if salary is not None else None
            if salary is None and y.get("ArbSalaryProjection") is not None \
                    and status in (V.STATUS_ARB, V.STATUS_PRE_ARB):
                salary = float(y["ArbSalaryProjection"])
                salary_source = "fg_arb_projection"
            if salary is None and status == V.STATUS_PRE_ARB:
                salary = V.league_minimum(season)
                salary_source = "modeled_league_min"
            if status == V.STATUS_FREE_AGENT:
                salary, salary_source = None, None
            arb_year = (_arb_year_for(raw_type.upper(), y.get("ArbYear"), svc,
                                      season, page_season)
                        if status == V.STATUS_ARB else None)
            rows.append({
                "mlb_id": int(mlb_id),
                "season": season,
                "team": team,
                "fg_contract_id": int(summ["ContractId"]),
                "contract_type": summ.get("ContractType"),
                "raw_type": raw_type,
                "status": status,
                "salary": float(salary) if salary is not None else None,
                "salary_source": salary_source,
                "is_guaranteed": guaranteed,
                "option_type": option_type,
                "option_buyout": (float(y["OptionBuyout"])
                                  if y.get("OptionBuyout") is not None else None),
                "arb_year": arb_year,
                "is_estimate": bool(y.get("isEstimate")),
                "service_time_raw": str(svc_raw) if svc_raw is not None else None,
                "service_years": svc,
                "cbt_hit": (float(y["TotalCBTHit"])
                            if y.get("TotalCBTHit") is not None else None),
                "deferral_note": deferral,
                "incentive_note": incentives,
                "source": SOURCE,
            })
    return rows, skipped


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def ingest_contracts(teams: tuple[str, ...] = TEAM_SLUGS, *,
                     from_dir: str | Path | None = None,
                     rate_limit_s: float = _DEFAULT_RATE_LIMIT_S) -> dict:
    """Fetch (or read saved) payroll pages and replace ``contracts``
    rows for every player found.

    The write is a snapshot replace keyed on ``mlb_id``: a player's old
    rows are deleted before his fresh rows are inserted, so a reworked
    contract can't leave stale seasons behind. Teams that are blocked
    or fail are reported and their players' existing rows are left as
    they were.
    """
    counts: dict = {"teams_ok": [], "teams_blocked": [], "teams_failed": [],
                    "players": 0, "rows": 0, "matched_players": 0,
                    "skipped": Counter()}
    all_rows: list[dict] = []
    for i, slug in enumerate(teams):
        try:
            if from_dir is not None:
                path = Path(from_dir) / f"{slug}.html"
                if not path.exists():
                    counts["teams_failed"].append(slug)
                    continue
                html = path.read_text(encoding="utf-8", errors="replace")
                # A saved page is as of when it was saved, not when ingested.
                page_as_of = date.fromtimestamp(path.stat().st_mtime)
            else:
                if i:
                    time.sleep(rate_limit_s)
                html = fetch_team_page(slug)
                page_as_of = date.today()
            page_season, records = extract_payroll(html)
            rows, skipped = parse_contract_records(records, slug, page_season)
            for r in rows:
                r["as_of"] = page_as_of
            counts["skipped"].update(skipped)
            all_rows.extend(rows)
            counts["teams_ok"].append(slug)
        except FetchBlocked as e:
            logger.warning("%s: %s", slug, e)
            counts["teams_blocked"].append(slug)
            # Once Cloudflare challenges us, more requests only dig the
            # hole deeper. Stop fetching live.
            if from_dir is None:
                counts["teams_blocked"].extend(
                    t for t in teams[i + 1:] if t not in counts["teams_blocked"])
                break
        except Exception as e:  # noqa: BLE001 — per-team isolation
            logger.warning("%s: ingest failed: %s", slug, e)
            counts["teams_failed"].append(slug)

    if not all_rows:
        return counts

    sess = Session()
    try:
        mlb_ids = {r["mlb_id"] for r in all_rows}
        id_map = dict(sess.query(Player.mlb_id, Player.id)
                      .filter(Player.mlb_id.in_(mlb_ids)).all())
        sess.query(Contract).filter(Contract.mlb_id.in_(mlb_ids)).delete(
            synchronize_session=False)
        today = date.today()
        # A player traded mid-offseason can appear on two pages.
        # Dedupe on the unique key.
        seen: set[tuple] = set()
        for r in all_rows:
            key = (r["mlb_id"], r["season"], r["fg_contract_id"])
            if key in seen:
                continue
            seen.add(key)
            sess.add(Contract(player_id=id_map.get(r["mlb_id"]), **{"as_of": today, **r}))
            counts["rows"] += 1
        sess.commit()
        counts["players"] = len(mlb_ids)
        counts["matched_players"] = sum(1 for m in mlb_ids if m in id_map)
    finally:
        sess.close()
    return counts


def contract_years_for_player(session, mlb_id: int,
                              from_season: int | None = None) -> list[V.ContractYear]:
    """Load a player's ``contracts`` rows as ``value.ContractYear``
    objects, ready for ``value.surplus_value``. Returns [] when the
    player has no contract on file. The valuation then models a
    default control schedule."""
    q = session.query(Contract).filter(Contract.mlb_id == mlb_id)
    if from_season is not None:
        q = q.filter(Contract.season >= from_season)
    out: dict[int, V.ContractYear] = {}
    for c in q.order_by(Contract.season, Contract.fg_contract_id.desc()).all():
        if c.season in out:  # overlapping contracts: keep the newest
            continue
        out[c.season] = V.ContractYear(
            season=c.season, status=c.status, salary=c.salary,
            buyout=c.option_buyout or 0.0, arb_year=c.arb_year,
        )
    return [out[s] for s in sorted(out)]
