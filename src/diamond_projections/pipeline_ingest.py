"""Ingest MLB Pipeline's draft prospect rankings into Player + ScoutingGrades.

Sibling to ``amateur_ingest.py`` (which scrapes the FanGraphs draft
board). Adds a SECOND amateur source so the pre-draft cohort isn't
limited to FG's early-cycle ~30-50 prospect preview. MLB Pipeline
publishes a 100-deep Top-100 from January onwards and bumps to
Top-150/Top-200 in April-May.

Source: MLB.com's GraphQL API at ``https://data-graph.mlb.com/graphql``.
The page ``/prospects/<year>-draft`` is server-rendered with a hydrated
Apollo cache that calls
``getPlayerRankingsFromSelection(slug:"sel-pr-<year>-draft")``. Probed
2026-05-05: ``sel-pr-2024-draft``, ``sel-pr-2025-draft``,
``sel-pr-2026-draft`` all return 100 ranks. ``sel-pr-<year>-2026-draft``
(the legacy slug spotted on the SSR page) returns empty for every year
we tested — looks like a deprecated alias kept around for backwards
compatibility, but the data lives under the canonical
``sel-pr-<year>-draft`` selection.

Player creation strategy. Mirrors ``amateur_ingest.py``: synthetic
``mlb_id = 9_500_000 + rank``. The 9_500_000 floor is chosen to stay
clear of FanGraphs' 9_000_000 + ``ID`` range (FG IDs are in the 2.7M
range, so FG's space tops out around ~12M; Pipeline's 9.5-9.6M wedge
is small but safe — only 100-250 entries per year and they don't
share IDs across years, so a per-year offset of 9_500_000 + (year -
2025) * 1000 + rank would keep things clean. The simpler 9_500_000 +
rank approach treats the latest run as authoritative; re-running
2026 just upserts the same synthetic IDs).

ScoutingGrades policy. ``ScoutingGrades.player_id`` is unique. When
the matched Player already has an FG-sourced ScoutingGrades row, we
DO NOT overwrite — the FG data is richer (full hit/raw/spd/fld/game
20-80 grades, full pitch-grade splits, FG school_type / variance).
For Pipeline-only prospects, we INSERT a Pipeline row carrying the
overall grade parsed from the bio's "Scouting grades:" line. This is
documented as the chosen design — if the schema later supports
multiple SG rows per player (composite `(player_id, data_source)`
key), revisit.

The ``ovr_rank`` field carries the Pipeline rank for Pipeline-only
rows. For FG-overlapping rows we leave the FG ovr_rank intact; the
Pipeline rank is therefore lost (acceptable tradeoff vs. clobbering
FG's full grade payload). Future schema work: add a
``pipeline_ovr_rank`` column and hold both alongside.

CLI:
    diamond ingest-pipeline-class --year 2026

Idempotent. Re-running upserts via synthetic mlb_id; no duplicates.
Rate limit: ≥2.5s between fetches (single fetch today, kept for
symmetry).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime

from sqlalchemy import select

from diamond_projections.amateur_ingest import (
    _PITCHER_POSITIONS,
    _POSITION_GROUP_MAP,
)
from diamond_projections.db import Session
from diamond_projections.models import Player, ScoutingGrades

logger = logging.getLogger(__name__)


_GRAPHQL_URL = "https://data-graph.mlb.com/graphql"
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_DEFAULT_RATE_LIMIT_S = 2.5
_RETRY_ATTEMPTS = 3

# Synthetic mlb_id offset for Pipeline-sourced amateurs.  9_500_000 sits
# above FG's 9_000_000 + ~3M ceiling, well above the live MLB ID
# ceiling (~840k as of 2026-05-05).
_SYNTHETIC_MLB_ID_OFFSET = 9_500_000

# Selection slug template MLB.com uses for draft-year prospect rankings.
# Verified empirically 2026-05-05 across 2024 / 2025 / 2026.
_SELECTION_SLUG_TEMPLATE = "sel-pr-{year}-draft"

# `_PITCHER_POSITIONS` and `_POSITION_GROUP_MAP` are imported from
# ``amateur_ingest`` so the two amateur sources share a single
# pitcher / position-group vocabulary. Slash positions (RHP/SS,
# LHP/OF) encode Pipeline two-way prospects — the leading token
# wins for the `is_pitcher` flag because the primary position is
# the one Pipeline writes scouting reports against.


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
# GraphQL query. We only request fields the Pipeline schema actually
# exposes — `gradesHitting`/`gradesPitching` exist but their subfield
# shape is undocumented on this endpoint, and introspection is
# disabled. The bio's free-text "Scouting grades: Hit: 50 | Power: 60 …"
# line is the practical source for tool grades; we parse it below.
_GRAPHQL_QUERY = """
query Q($slug: String!, $limit: Int) {
  getPlayerRankingsFromSelection(slug: $slug, limit: $limit) {
    rank
    playerEntity {
      __typename
      eta
      position
      player {
        __typename
        ... on Person {
          id
          fullName
          firstName
          lastName
          birthDate
          height
          weight
          primaryPosition { abbreviation type name }
          useName
          useLastName
          middleName
          isPlayer
          draftYear
          birthCity
          birthStateProvince
          birthCountry
        }
      }
      prospectBio { contentText }
    }
  }
}
""".strip()


def _fetch_pipeline_selection(slug: str, limit: int = 250,
                              timeout_s: float = 30.0) -> list[dict]:
    """POST the GraphQL query for an arbitrary ranking selection.

    Returns the raw `getPlayerRankingsFromSelection` array (list of
    dicts with `rank` + `playerEntity`). Empty list means MLB Pipeline
    hasn't yet published the structured ranking for ``slug`` — they
    sometimes publish to the prose article first and the GraphQL
    selection lags by a few weeks.

    Known slug forms:
      - ``sel-pr-<year>-draft``   draft class (amateur prospects)
      - ``sel-pr-<year>-top100``  Top-100 prospects list (pro minor leaguers)
    """
    payload = json.dumps({
        "query": _GRAPHQL_QUERY,
        "variables": {"slug": slug, "limit": limit},
    })
    last_err: Exception | None = None
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            result = subprocess.run(
                [
                    "curl", "-sSL",
                    "--max-time", str(int(timeout_s)),
                    "--retry", "0",
                    "-X", "POST",
                    "-H", "Content-Type: application/json",
                    "-H", f"User-Agent: {_USER_AGENT}",
                    "-d", payload,
                    "-w", "%{http_code}",
                    _GRAPHQL_URL,
                ],
                capture_output=True, text=True, check=True,
            )
            body_with_code = result.stdout
            body, code_str = body_with_code[:-3], body_with_code[-3:]
            try:
                code = int(code_str)
            except ValueError:
                raise RuntimeError(f"curl trailer not numeric: {code_str!r}")
            if code >= 400:
                raise RuntimeError(
                    f"HTTP {code} from {_GRAPHQL_URL} "
                    f"(slug={slug}); body[:500]={body[:500]!r}"
                )
            data = json.loads(body)
            arr = (data.get("data") or {}).get(
                "getPlayerRankingsFromSelection"
            )
            errors = data.get("errors") or []
            if errors and arr is None:
                # All-or-nothing failure — no data returned. Bail.
                raise RuntimeError(
                    f"GraphQL errors for slug={slug} "
                    f"(no data): {errors[:2]}"
                )
            if errors:
                # Partial data — log a warning and proceed. MLB Pipeline
                # occasionally returns a non-int primaryPosition.code
                # ("O" for outfielders) that fails GraphQL Int
                # validation; the rest of the response is fine.
                logger.warning(
                    "Pipeline GraphQL returned %d partial errors for "
                    "slug=%s; proceeding with %d entries. First error: "
                    "%s", len(errors), slug, len(arr or []),
                    str(errors[0])[:200],
                )
            return arr or []
        except (subprocess.CalledProcessError, RuntimeError,
                json.JSONDecodeError) as e:
            last_err = e
            wait = 2 ** (attempt + 1)
            logger.warning(
                "Pipeline slug=%s fetch attempt %d failed (%s); "
                "retrying in %ds", slug, attempt + 1, e, wait,
            )
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _fetch_pipeline_draft(year: int, limit: int = 250,
                          timeout_s: float = 30.0) -> list[dict]:
    """Convenience wrapper for the draft-class slug
    (``sel-pr-<year>-draft``)."""
    return _fetch_pipeline_selection(
        _SELECTION_SLUG_TEMPLATE.format(year=year),
        limit=limit, timeout_s=timeout_s,
    )


def fetch_mlb_pipeline_top100(
    year: int, limit: int = 150, timeout_s: float = 30.0,
) -> list[dict]:
    """Fetch MLB Pipeline's official Top-100 prospects list (pro
    minor-leaguers, not draft amateurs).

    Returns the raw ``getPlayerRankingsFromSelection`` array. Each
    entry has ``rank`` and ``playerEntity.player.id`` (the real MLB
    ID — these are pros, not synthetic-id amateurs). Used by the
    Streamlit Top-100 comparison page; no DB persistence today.

    The structured selection lives at slug ``sel-pr-<year>-top100``.
    Verified empirically 2026-05-05 against the page at
    ``https://www.mlb.com/prospects/<year>``.
    """
    return _fetch_pipeline_selection(
        f"sel-pr-{year}-top100", limit=limit, timeout_s=timeout_s,
    )


# ---------------------------------------------------------------------------
# Field parsers
# ---------------------------------------------------------------------------
_HEIGHT_RE = re.compile(r"(\d+)\s*'\s*(\d+)\"?")


def _parse_height(s: str | None) -> int | None:
    """Pipeline encodes height as ``6' 2"`` or ``6'2``. Returns inches."""
    if not s:
        return None
    m = _HEIGHT_RE.search(s)
    if not m:
        try:
            return int(s)
        except (ValueError, TypeError):
            return None
    return int(m.group(1)) * 12 + int(m.group(2))


def _parse_birth_date(s: str | None) -> date | None:
    if not s:
        return None
    # MLB API standard ISO YYYY-MM-DD.
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


# Bio scouting-grade line. Examples:
#   "<strong>Scouting grades:</strong> Hit: 50 | Power: 45 | Run: 60 | Arm: 55 | Field: 55 | Overall: 50</p>"
#   "<strong>Scouting grades:</strong> Fastball: 70 | Slider: 60 | Curve: 50 | Changeup: 50 | Control: 55 | Overall: 60</p>"
# Tolerant to HTML noise inside the line.
_GRADES_LINE_RE = re.compile(
    r"Scouting grades?[:\s]*</strong>([^<]+?)(?:</p>|<)", flags=re.IGNORECASE,
)
_GRADE_TOKEN_RE = re.compile(
    r"\b([A-Z][a-zA-Z ]+?)\s*:\s*(\d{2})\b",
)


def _parse_grades_from_bio(bio_html: str | None) -> dict[str, int]:
    """Extract a {grade_name: int} dict from the bio's grade line.

    Returns an empty dict if no grade line was found. Hitter keys:
    Hit, Power, Run, Arm, Field, Overall. Pitcher keys: Fastball,
    Slider, Curve, Curveball, Changeup, Control, Cutter, Splitter,
    Overall. The keys are normalized to lowercase ascii.
    """
    if not bio_html:
        return {}
    m = _GRADES_LINE_RE.search(bio_html)
    if not m:
        return {}
    line = m.group(1)
    out: dict[str, int] = {}
    for tm in _GRADE_TOKEN_RE.finditer(line):
        key = tm.group(1).strip().lower()
        try:
            val = int(tm.group(2))
        except ValueError:
            continue
        if 20 <= val <= 80:  # 20-80 scouting scale sanity check
            out[key] = val
    return out


def _is_pitcher(position: str | None) -> bool:
    if not position:
        return False
    # Two-way / slash positions: leading token wins.
    head = position.split("/")[0].upper().strip()
    return head in _PITCHER_POSITIONS


def _position_group(position: str | None, is_pitcher: bool) -> str:
    if is_pitcher:
        return "SP"
    if not position:
        return "OF"
    head = position.split("/")[0].upper().strip()
    return _POSITION_GROUP_MAP.get(head, "OF")


def _truncated_position(position: str | None, is_pitcher: bool) -> str | None:
    """Fit Player.primary_position (VARCHAR(2)).

    Pipeline uses RHP/LHP/SIRP — none fit. Pitchers store as ``SP``
    (Player.is_pitcher carries the rest). Slash positions take the
    leading 2-char token if it fits.
    """
    if is_pitcher:
        return "SP"
    if not position:
        return None
    head = position.split("/")[0].upper().strip()
    return head if len(head) <= 2 else head[:2]


# ---------------------------------------------------------------------------
# Player + ScoutingGrades upsert
# ---------------------------------------------------------------------------
def _build_player_kwargs(entry: dict, year: int) -> dict | None:
    """Map a Pipeline ranking entry → Player constructor kwargs.

    Returns None if the entry lacks usable name fields.
    """
    pe = entry.get("playerEntity") or {}
    p = pe.get("player") or {}
    rank = entry.get("rank")
    if not isinstance(rank, int) or rank < 1:
        return None
    synthetic_mlb_id = _SYNTHETIC_MLB_ID_OFFSET + rank

    first = (p.get("firstName") or "").strip()
    last = (p.get("lastName") or "").strip()
    full = (p.get("fullName") or f"{first} {last}").strip()
    if not first or not last:
        return None

    position = (pe.get("position") or "").strip().upper() or None
    is_p = _is_pitcher(position)
    pg = _position_group(position, is_p)

    bd = _parse_birth_date(p.get("birthDate"))
    height = _parse_height(p.get("height"))
    weight_raw = p.get("weight")
    try:
        weight = int(weight_raw) if weight_raw is not None else None
    except (ValueError, TypeError):
        weight = None

    country = (p.get("birthCountry") or "USA").strip() or "USA"
    pp = _truncated_position(position, is_p)

    return {
        "mlb_id": synthetic_mlb_id,
        "name_first": first,
        "name_last": last,
        "name_full": full,
        "birth_date": bd,
        "height_inches": height,
        "weight_lbs": weight,
        # Pipeline's free-form Bats/Throws aren't in the structured
        # response (they live in the Person.batSide/pitchHand fields
        # which the schema rejects in our query); leave None unless
        # we already have them from another source.
        "bats": None,
        "throws": None,
        "draft_year": year,
        "draft_round": None,
        "draft_pick": None,
        "country": country,
        "primary_position": pp,
        "position_group": pg,
        "is_pitcher": is_p,
    }


def _build_grade_kwargs(entry: dict) -> dict:
    """Map a Pipeline entry → ScoutingGrades kwargs.

    Pipeline's free-text bio carries the 20-80 scouting grades. We
    parse what's there and leave the rest NULL. Note: Pipeline grade
    keys differ from FG's:
      hitter: Hit, Power, Run, Arm, Field, Overall
      pitcher: Fastball, Slider, Curve(ball), Changeup, Control,
               Cutter, Splitter, Overall
    Mapped to ScoutingGrades columns:
      Hit       → hit_future
      Power     → raw_future (FG's "raw power")
      Run       → spd_future
      Arm       → (no direct column — FG doesn't track arm grade)
      Field     → fld_future
      Overall   → fv (Pipeline's "Overall" grade is its FV equivalent)
      Fastball  → fb_grade
      Curve(ball) → cb_grade
      Slider    → sl_grade
      Changeup  → ch_grade
      Control   → cmd_grade
    Pipeline-specific extras (Arm, Cutter, Splitter) have no column;
    dropped. ``hit_present`` etc are left NULL (Pipeline only
    publishes the future grade in the public bio).
    """
    pe = entry.get("playerEntity") or {}
    bio_list = pe.get("prospectBio") or []
    bio_html = bio_list[0].get("contentText") if bio_list else None
    grades = _parse_grades_from_bio(bio_html)

    overall = grades.get("overall")
    rank = entry.get("rank")
    return {
        "fg_player_id": None,  # Pipeline-sourced — leave FG ID slot empty
        "fg_minor_master_id": None,
        "fv": overall,
        "ovr_rank": rank,
        "org_rank": None,
        # Hitter present grades not published; future = the lone grade.
        "hit_present": None,
        "hit_future": grades.get("hit"),
        "raw_present": None,
        "raw_future": grades.get("power"),
        "spd_present": None,
        "spd_future": grades.get("run"),
        "fld_present": None,
        "fld_future": grades.get("field"),
        "game_present": None,
        "game_future": None,  # Pipeline doesn't publish "Game" power
        # Pitcher grades.  "curve" and "curveball" both appear in
        # Pipeline bios — coalesce.
        "fb_grade": grades.get("fastball"),
        "cb_grade": grades.get("curve") or grades.get("curveball"),
        "sl_grade": grades.get("slider"),
        "ch_grade": grades.get("changeup"),
        "cmd_grade": grades.get("control") or grades.get("command"),
        # Pipeline doesn't publish HS/JC/4YR classification on the
        # ranking row; the bio prose has it but parsing prose is
        # noisy. Leave NULL — predraft.py treats missing school_type
        # as a no-op.
        "school_type": None,
        "variance": None,
        "signed_bonus": None,
        "data_source": "mlb_pipeline",
    }


@dataclass
class PipelineIngestReport:
    year: int = 0
    fetched_prospects: int = 0
    players_created: int = 0
    players_updated: int = 0
    players_matched_existing: int = 0
    grades_created: int = 0
    grades_updated: int = 0
    grades_skipped_fg: int = 0  # FG row already present, did not overwrite
    skipped_no_name: int = 0
    top_by_rank: list[tuple[int, int | None, str, str]] = field(
        default_factory=list
    )
    position_dist: dict = field(default_factory=dict)
    country_dist: dict = field(default_factory=dict)
    no_dob_count: int = 0
    no_height_count: int = 0
    no_grades_count: int = 0


def _find_existing_player(session, entry: dict, synthetic_mlb_id: int,
                          name_lookup: dict) -> Player | None:
    """Match a Pipeline entry against an existing Player.

    Same two-step pattern as ``amateur_ingest._find_existing_player``:
    first the synthetic mlb_id (re-run idempotency), then a name
    lookup with optional birth-date proximity tiebreak.
    """
    existing = session.execute(
        select(Player).where(Player.mlb_id == synthetic_mlb_id)
    ).scalar_one_or_none()
    if existing:
        return existing

    pe = entry.get("playerEntity") or {}
    p = pe.get("player") or {}
    first = (p.get("firstName") or "").strip().lower()
    last = (p.get("lastName") or "").strip().lower()
    full = (p.get("fullName") or "").strip().lower()
    if not first or not last:
        return None
    pip_birth = _parse_birth_date(p.get("birthDate"))

    # Try full name first, then "first last", then "last first-initial"
    # as a permissive fallback (catches "JoJo Parker" vs "Jo Jo Parker"
    # punctuation drift).
    keys: list[str] = []
    if full:
        keys.append(full)
    keys.append(f"{first} {last}")

    seen = set()
    for key in keys:
        if not key or key in seen:
            continue
        seen.add(key)
        candidates = name_lookup.get(key, [])
        if not candidates:
            continue
        if len(candidates) == 1:
            c = candidates[0]
            if pip_birth and c.birth_date:
                if abs((c.birth_date - pip_birth).days) < 365:
                    return c
                continue
            return c
        if pip_birth:
            for c in candidates:
                if c.birth_date and abs(
                        (c.birth_date - pip_birth).days) < 365:
                    return c

    # Last-name + first-initial fallback. Only fires if the previous
    # passes failed AND the candidate has a birth date within 1 year.
    fi_key = f"{first[:1]} {last}" if first else None
    if fi_key:
        for fl_key in (fi_key,):
            for full_key, players in name_lookup.items():
                if not full_key.endswith(" " + last):
                    continue
                # match if the first letter of the lookup name aligns.
                head = full_key.split(" ", 1)[0]
                if not head or head[0] != first[:1]:
                    continue
                if pip_birth:
                    for c in players:
                        if c.birth_date and abs(
                                (c.birth_date - pip_birth).days) < 365:
                            return c
    return None


def _upsert_player(session, kwargs: dict,
                   existing: Player | None) -> tuple[Player, str]:
    """Create or update a Player row.

    Returns (Player, status) — same semantics as amateur_ingest.
    """
    if existing is None:
        p = Player(**kwargs)
        session.add(p)
        session.flush()
        return p, "created"

    # Synthetic-id row (either ours from a previous Pipeline run or an
    # FG synthetic) — refresh bio fields. Real MLB-API-sourced rows
    # are left untouched.
    is_synthetic = (existing.mlb_id is not None
                    and existing.mlb_id >= 9_000_000)
    if is_synthetic:
        # Don't clobber ID, and don't overwrite a non-None FG-sourced
        # field with None. Pipeline often has fewer fields populated
        # than FG, so the rule is "fill gaps, never erase".
        for k, v in kwargs.items():
            if k == "mlb_id":
                continue
            if v is not None and getattr(existing, k, None) in (None, ""):
                setattr(existing, k, v)
            elif v is not None and not getattr(existing, k, None):
                setattr(existing, k, v)
        return existing, "updated"
    return existing, "matched"


def _upsert_grades(session, player: Player,
                   grade_kwargs: dict) -> str:
    """Insert or update ScoutingGrades.

    Design choice: when an existing FG-sourced ScoutingGrades row is
    present, DO NOT overwrite the FG-rich fields (full grade splits,
    school_type, variance, signing bonus). But DO write Pipeline's
    Overall grade into the dedicated ``pipeline_fv`` column so both
    scouting houses' headline grades are visible to the model when
    they disagree (De-Paula-class cases). For Pipeline-only prospects
    we INSERT a fresh row tagged data_source='mlb_pipeline' with both
    ``fv`` and ``pipeline_fv`` set to the same value (Pipeline is the
    only source).

    Returns one of: 'created' / 'updated' / 'skipped_fg'.
    """
    pipeline_overall = grade_kwargs.get("fv")
    existing_sg = session.execute(
        select(ScoutingGrades).where(ScoutingGrades.player_id == player.id)
    ).scalar_one_or_none()
    if existing_sg is None:
        # Pipeline-only — store the same value in both columns so
        # downstream readers don't need to special-case.
        kwargs = dict(grade_kwargs)
        kwargs["pipeline_fv"] = pipeline_overall
        sg = ScoutingGrades(player_id=player.id, **kwargs)
        session.add(sg)
        return "created"
    if existing_sg.data_source == "fangraphs":
        # Honor FG as authoritative for the FG-rich fields, but write
        # Pipeline's Overall into pipeline_fv so disagreements are
        # available to the comp model.
        if pipeline_overall is not None:
            existing_sg.pipeline_fv = pipeline_overall
        return "skipped_fg"
    # Existing row from Pipeline (or another non-FG source) — refresh.
    for k, v in grade_kwargs.items():
        if v is not None:
            setattr(existing_sg, k, v)
    if pipeline_overall is not None:
        existing_sg.pipeline_fv = pipeline_overall
    return "updated"


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def ingest_pipeline_class(
    year: int,
    rate_limit_s: float = _DEFAULT_RATE_LIMIT_S,
    limit: int = 250,
) -> PipelineIngestReport:
    """Ingest MLB Pipeline's ``<year>-draft`` rankings.

    Idempotent: re-running upserts via synthetic mlb_id; no duplicate
    rows. ``draft_round`` / ``draft_pick`` stay NULL until the actual
    draft (post-draft ingest in ``ingest.py`` fills them).
    """
    report = PipelineIngestReport(year=year)

    logger.info("Fetching MLB Pipeline draft rankings: sel-pr-%d-draft", year)
    entries = _fetch_pipeline_draft(year, limit=limit)
    report.fetched_prospects = len(entries)
    logger.info(
        "  parsed %d Pipeline entries for sel-pr-%d-draft",
        len(entries), year,
    )
    if not entries:
        logger.warning(
            "Pipeline returned 0 entries for %d — selection may not "
            "yet be published. Check the prose article at "
            "/milb/news/top-150-mlb-draft-prospects-for-%d for "
            "ground truth.", year, year,
        )

    # Aggregate distributions up-front so a partial commit still
    # surfaces useful diagnostics.
    report.position_dist = dict(Counter(
        ((e.get("playerEntity") or {}).get("position") or "?")
        for e in entries
    ))
    report.country_dist = dict(Counter(
        (((e.get("playerEntity") or {}).get("player") or {})
         .get("birthCountry") or "?")
        for e in entries
    ))
    report.no_dob_count = sum(
        1 for e in entries
        if not ((e.get("playerEntity") or {}).get("player") or {}).get("birthDate")
    )
    report.no_height_count = sum(
        1 for e in entries
        if not ((e.get("playerEntity") or {}).get("player") or {}).get("height")
    )
    report.no_grades_count = sum(
        1 for e in entries
        if not _parse_grades_from_bio(
            (((e.get("playerEntity") or {}).get("prospectBio") or [{}])[0]
             .get("contentText"))
        )
    )

    # Top 10 — Pipeline ranks 1..N, so just slice (already sorted by
    # rank in the response).
    sorted_top = sorted(entries, key=lambda e: e.get("rank", 9999))[:10]
    report.top_by_rank = []
    for e in sorted_top:
        pe = e.get("playerEntity") or {}
        p = pe.get("player") or {}
        bio_list = pe.get("prospectBio") or []
        bio = bio_list[0].get("contentText") if bio_list else None
        overall = _parse_grades_from_bio(bio).get("overall")
        report.top_by_rank.append((
            e.get("rank") or 0,
            overall,
            p.get("fullName") or f"{p.get('firstName')} {p.get('lastName')}",
            pe.get("position") or "?",
        ))

    session = Session()
    try:
        all_players = session.execute(select(Player)).scalars().all()
        name_lookup: dict[str, list[Player]] = {}
        for p in all_players:
            full = (p.name_full or "").strip().lower()
            if not full:
                continue
            name_lookup.setdefault(full, []).append(p)

        for entry in entries:
            player_kwargs = _build_player_kwargs(entry, year)
            if player_kwargs is None:
                report.skipped_no_name += 1
                continue

            existing = _find_existing_player(
                session, entry, player_kwargs["mlb_id"], name_lookup,
            )
            player, p_status = _upsert_player(
                session, player_kwargs, existing,
            )
            if p_status == "created":
                report.players_created += 1
            elif p_status == "updated":
                report.players_updated += 1
            else:
                report.players_matched_existing += 1

            grade_kwargs = _build_grade_kwargs(entry)
            g_status = _upsert_grades(session, player, grade_kwargs)
            if g_status == "created":
                report.grades_created += 1
            elif g_status == "updated":
                report.grades_updated += 1
            else:  # skipped_fg
                report.grades_skipped_fg += 1

        session.commit()
        logger.info(
            "Year %d Pipeline committed: %d created / %d updated / "
            "%d matched-existing; grades: %d created / %d updated / "
            "%d skipped (FG present)",
            year, report.players_created, report.players_updated,
            report.players_matched_existing,
            report.grades_created, report.grades_updated,
            report.grades_skipped_fg,
        )
    except Exception:
        session.rollback()
        logger.exception("Pipeline ingest commit failed; rolled back.")
        raise
    finally:
        session.close()

    time.sleep(rate_limit_s)
    return report


def ingest_pipeline_top100(
    year: int,
    rate_limit_s: float = _DEFAULT_RATE_LIMIT_S,
) -> dict:
    """Ingest scouting grades from MLB Pipeline's Top 100 prospects list.

    Unlike ``ingest_pipeline_class`` (which works on draft-amateur
    synthetic IDs), the Top 100 entries carry REAL MLB IDs since
    they're already-signed pros. We match by mlb_id and write
    ``pipeline_fv`` (and other Pipeline grades) into the existing
    ScoutingGrades row — without touching FG-sourced fields.

    Returns counts dict.
    """
    logger.info("Fetching MLB Pipeline Top-100: sel-pr-%d-top100", year)
    entries = fetch_mlb_pipeline_top100(year)
    logger.info("  parsed %d entries", len(entries))

    counts = {
        "fetched": len(entries),
        "matched": 0,
        "grades_created": 0,
        "grades_updated": 0,
        "grades_skipped_fg": 0,
        "skipped_no_match": 0,
        "skipped_no_grades": 0,
    }

    session = Session()
    try:
        # mlb_id → Player lookup
        mlb_to_player: dict[int, Player] = {}
        for p in session.execute(select(Player)).scalars().all():
            if p.mlb_id is not None:
                mlb_to_player[int(p.mlb_id)] = p

        for entry in entries:
            pe = entry.get("playerEntity") or {}
            inner = pe.get("player") or {}
            mlb_id = inner.get("id")
            if mlb_id is None:
                counts["skipped_no_match"] += 1
                continue
            player = mlb_to_player.get(int(mlb_id))
            if player is None:
                counts["skipped_no_match"] += 1
                continue
            counts["matched"] += 1

            grade_kwargs = _build_grade_kwargs(entry)
            if grade_kwargs.get("fv") is None:
                counts["skipped_no_grades"] += 1
                continue

            g_status = _upsert_grades(session, player, grade_kwargs)
            if g_status == "created":
                counts["grades_created"] += 1
            elif g_status == "updated":
                counts["grades_updated"] += 1
            else:
                counts["grades_skipped_fg"] += 1

        session.commit()
        logger.info(
            "Pipeline Top-100 ingest: matched %d, grades %d created / "
            "%d updated / %d FG-present (pipeline_fv stamped); "
            "%d skipped no-match, %d skipped no-grades",
            counts["matched"], counts["grades_created"],
            counts["grades_updated"], counts["grades_skipped_fg"],
            counts["skipped_no_match"], counts["skipped_no_grades"],
        )
    except Exception:
        session.rollback()
        logger.exception("Pipeline Top-100 ingest commit failed; rolled back.")
        raise
    finally:
        session.close()

    time.sleep(rate_limit_s)
    return counts
